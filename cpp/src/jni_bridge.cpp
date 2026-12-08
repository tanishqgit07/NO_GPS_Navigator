// JNI bridge (PLAYBOOK 6.4): thin, exception-safe glue between org.abraxas.dr.JniBridge (Kotlin) and the
// header-only Engine. Flat double arrays only; layouts are documented in engine.hpp and mirrored in JniBridge.kt.
// Every entry point catches everything: no C++ exception crosses the JNI boundary (an IllegalStateException is
// raised on the Java side instead). Handles come from a fixed-slot registry, so null, stale and twice-destroyed
// handles return R_INVALID_HANDLE instead of touching freed memory.
//
// ML speed model: nativeLoadModel parses an ABXM asset once per process; every engine created afterwards shares the
// immutable model (rung 3 then aids with it). nativeSetModel replaces it for one engine (replay / tests). A refused
// asset leaves ML off and is logged; navigation never depends on it.
#include <jni.h>

#include <cstdint>
#include <memory>
#include <mutex>
#include <new>
#include <stdexcept>
#include <vector>

#include "abraxas/engine.hpp"
#include "abraxas/handles.hpp"
#include "abraxas/ml_model.hpp"

#ifdef __ANDROID__
#include <android/log.h>
#define ABRAXAS_LOG(...) __android_log_print(ANDROID_LOG_INFO, "AbraxasML", __VA_ARGS__)
#else
#define ABRAXAS_LOG(...) ((void)0)
#endif

using abraxas::Engine;
using abraxas::GnssFix;
using abraxas::Status;
namespace L = abraxas::layout;

namespace {

abraxas::HandleRegistry<Engine, 16>& registry() {
  static abraxas::HandleRegistry<Engine, 16> r;
  return r;
}

struct DefaultModel {
  std::mutex mu;
  std::shared_ptr<const abraxas::SpeedModel> model;
  abraxas::MlModelStatus status = abraxas::MlModelStatus::None;
};
DefaultModel& default_model() {
  static DefaultModel d;
  return d;
}

// Copy a Java byte[] and parse it as an ABXM asset (null array: no model).
abraxas::MlModelStatus parse_model(JNIEnv* env, jbyteArray bytes, std::shared_ptr<const abraxas::SpeedModel>& out) {
  out.reset();
  if (bytes == nullptr) return abraxas::MlModelStatus::None;
  const jsize n = env->GetArrayLength(bytes);
  std::vector<std::uint8_t> buf(static_cast<std::size_t>(n));
  if (n > 0) env->GetByteArrayRegion(bytes, 0, n, reinterpret_cast<jbyte*>(buf.data()));
  auto m = std::make_shared<abraxas::SpeedModel>();
  const abraxas::MlModelStatus st = abraxas::SpeedModel::parse(buf.data(), buf.size(), *m);
  if (st == abraxas::MlModelStatus::Ok) {
    out = std::move(m);
    ABRAXAS_LOG("speed model loaded: %zu nodes, features v%s, manifest %s", out->n_nodes(),
                out->feature_version.c_str(), out->manifest_hash.c_str());
  } else {
    ABRAXAS_LOG("speed model refused (%s): ML off", abraxas::ml_model_status_text(st));
  }
  return st;
}

void throw_ise(JNIEnv* env, const char* msg) {
  if (env->ExceptionCheck()) return;
  jclass cls = env->FindClass("java/lang/IllegalStateException");
  if (cls != nullptr) env->ThrowNew(cls, msg);
}

// RAII guard: GetDoubleArrayElements is always paired with ReleaseDoubleArrayElements, also on error paths.
class DoubleArray {
 public:
  DoubleArray(JNIEnv* env, jdoubleArray arr, jint mode) : env_(env), arr_(arr), mode_(mode) {
    if (arr_ != nullptr) {
      len_ = env_->GetArrayLength(arr_);
      ptr_ = env_->GetDoubleArrayElements(arr_, nullptr);
    }
  }
  ~DoubleArray() {
    if (ptr_ != nullptr) env_->ReleaseDoubleArrayElements(arr_, ptr_, mode_);
  }
  DoubleArray(const DoubleArray&) = delete;
  DoubleArray& operator=(const DoubleArray&) = delete;
  double* data() const { return ptr_; }
  std::size_t size() const { return static_cast<std::size_t>(len_); }

 private:
  JNIEnv* env_;
  jdoubleArray arr_;
  jint mode_;
  jsize len_ = 0;
  jdouble* ptr_ = nullptr;
};

template <class Fn>
jint with_engine(JNIEnv* env, jlong h, Fn fn) {
  try {
    std::unique_lock<std::mutex> lk;
    Engine* e = registry().acquire(static_cast<std::int64_t>(h), lk);
    if (e == nullptr) return L::R_INVALID_HANDLE;
    return static_cast<jint>(fn(*e));
  } catch (const std::exception& ex) {
    throw_ise(env, ex.what());
  } catch (...) {
    throw_ise(env, "abraxas native engine: unknown C++ exception");
  }
  return L::R_INTERNAL_ERROR;
}

}  // namespace

extern "C" {

JNIEXPORT jlong JNICALL Java_org_abraxas_dr_JniBridge_nativeCreate(JNIEnv* env, jobject, jdoubleArray params) {
  try {
    DoubleArray p(env, params, JNI_ABORT);
    if (p.data() == nullptr) return 0;
    Engine* e = new (std::nothrow) Engine();
    if (e == nullptr) return 0;
    {
      DefaultModel& d = default_model();
      std::lock_guard<std::mutex> lk(d.mu);
      e->set_model(d.model, d.status);
    }
    if (e->configure(p.data(), p.size()) != Status::Ok) {
      delete e;
      return 0;
    }
    const std::int64_t h = registry().add(e);
    if (h == 0) delete e;
    return static_cast<jlong>(h);
  } catch (...) {
    throw_ise(env, "abraxas native engine: create failed");
  }
  return 0;
}

JNIEXPORT jint JNICALL Java_org_abraxas_dr_JniBridge_nativePushImu(JNIEnv* env, jobject, jlong h, jlong t_ns,
                                                                   jdouble ax, jdouble ay, jdouble az, jdouble gx,
                                                                   jdouble gy, jdouble gz) {
  return with_engine(env, h, [&](Engine& e) {
    return e.push_imu_ns(static_cast<std::int64_t>(t_ns), abraxas::vec3(ax, ay, az), abraxas::vec3(gx, gy, gz));
  });
}

JNIEXPORT jint JNICALL Java_org_abraxas_dr_JniBridge_nativePushImuSec(JNIEnv* env, jobject, jlong h, jdouble t,
                                                                      jdouble ax, jdouble ay, jdouble az,
                                                                      jdouble gx, jdouble gy, jdouble gz) {
  return with_engine(env, h, [&](Engine& e) {
    return e.push_imu_s(t, abraxas::vec3(ax, ay, az), abraxas::vec3(gx, gy, gz));
  });
}

JNIEXPORT jint JNICALL Java_org_abraxas_dr_JniBridge_nativePushGnss(JNIEnv* env, jobject, jlong h, jlong t_ns,
                                                                    jdouble lat, jdouble lon, jdouble alt,
                                                                    jdouble acc_h, jdouble acc_v, jdouble speed,
                                                                    jdouble bearing, jint flags) {
  return with_engine(env, h, [&](Engine& e) {
    return e.push_gnss_llh_ns(static_cast<std::int64_t>(t_ns), lat, lon, alt, acc_h, acc_v, speed, bearing, flags);
  });
}

JNIEXPORT jint JNICALL Java_org_abraxas_dr_JniBridge_nativePushGnssEnu(JNIEnv* env, jobject, jlong h, jdouble t,
                                                                       jdouble e_m, jdouble n_m, jdouble u_m,
                                                                       jdouble acc_h, jdouble acc_v, jdouble speed,
                                                                       jdouble course_deg) {
  return with_engine(env, h, [&](Engine& e) {
    GnssFix fx;
    fx.t = t;
    fx.p = abraxas::vec3(e_m, n_m, u_m);
    fx.acc_h = acc_h;
    fx.acc_v = acc_v;
    fx.speed = speed;
    fx.course_deg = course_deg;
    return e.push_gnss_enu(fx);
  });
}

JNIEXPORT jint JNICALL Java_org_abraxas_dr_JniBridge_nativeFinish(JNIEnv* env, jobject, jlong h) {
  return with_engine(env, h, [&](Engine& e) {
    e.finish();
    return Status::Ok;
  });
}

JNIEXPORT jint JNICALL Java_org_abraxas_dr_JniBridge_nativeGetState(JNIEnv* env, jobject, jlong h,
                                                                    jdoubleArray out) {
  return with_engine(env, h, [&](Engine& e) {
    DoubleArray o(env, out, 0);
    if (o.data() == nullptr) return Status::BadInput;
    return e.get_state(o.data(), o.size());
  });
}

JNIEXPORT jint JNICALL Java_org_abraxas_dr_JniBridge_nativeGetDiag(JNIEnv* env, jobject, jlong h, jdoubleArray out) {
  return with_engine(env, h, [&](Engine& e) {
    DoubleArray o(env, out, 0);
    if (o.data() == nullptr) return Status::BadInput;
    return e.get_diag(o.data(), o.size());
  });
}

// Process-wide speed model for engines created from now on; returns the MODEL_* load status.
JNIEXPORT jint JNICALL Java_org_abraxas_dr_JniBridge_nativeLoadModel(JNIEnv* env, jobject, jbyteArray bytes) {
  try {
    std::shared_ptr<const abraxas::SpeedModel> m;
    const abraxas::MlModelStatus st = parse_model(env, bytes, m);
    DefaultModel& d = default_model();
    std::lock_guard<std::mutex> lk(d.mu);
    d.model = m;
    d.status = st;
    return static_cast<jint>(st);
  } catch (...) {
    throw_ise(env, "abraxas native engine: model load failed");
  }
  return L::R_INTERNAL_ERROR;
}

// Replace the speed model of one engine (null: none); returns the MODEL_* load status.
JNIEXPORT jint JNICALL Java_org_abraxas_dr_JniBridge_nativeSetModel(JNIEnv* env, jobject, jlong h, jbyteArray bytes) {
  std::shared_ptr<const abraxas::SpeedModel> m;
  abraxas::MlModelStatus st = abraxas::MlModelStatus::None;
  try {
    st = parse_model(env, bytes, m);  // parse outside the engine lock
  } catch (...) {
    throw_ise(env, "abraxas native engine: model load failed");
    return L::R_INTERNAL_ERROR;
  }
  const jint r = with_engine(env, h, [&](Engine& e) {
    e.set_model(m, st);
    return Status::Ok;
  });
  return r == static_cast<jint>(Status::Ok) ? static_cast<jint>(st) : r;
}

JNIEXPORT jint JNICALL Java_org_abraxas_dr_JniBridge_nativeGetMl(JNIEnv* env, jobject, jlong h, jdoubleArray out) {
  return with_engine(env, h, [&](Engine& e) {
    DoubleArray o(env, out, 0);
    if (o.data() == nullptr) return Status::BadInput;
    return e.get_ml(o.data(), o.size());
  });
}

// JNI-06 device check only: forces an internal C++ exception, which must surface as IllegalStateException.
JNIEXPORT jint JNICALL Java_org_abraxas_dr_JniBridge_nativeForceError(JNIEnv* env, jobject, jlong h) {
  return with_engine(env, h, [&](Engine&) -> Status { throw std::runtime_error("forced error (JNI-06 test)"); });
}

JNIEXPORT jint JNICALL Java_org_abraxas_dr_JniBridge_nativeDestroy(JNIEnv* env, jobject, jlong h) {
  try {
    Engine* e = registry().remove(static_cast<std::int64_t>(h));
    if (e == nullptr) return L::R_INVALID_HANDLE;
    delete e;
    return static_cast<jint>(Status::Ok);
  } catch (...) {
    throw_ise(env, "abraxas native engine: destroy failed");
  }
  return L::R_INTERNAL_ERROR;
}

}  // extern "C"
