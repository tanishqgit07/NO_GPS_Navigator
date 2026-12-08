import javax.inject.Inject
import org.gradle.process.ExecOperations

plugins {
    id("com.android.application")
    id("org.jetbrains.kotlin.android")
}

android {
    namespace = "org.abraxas.dr"
    compileSdk = 35
    ndkVersion = "27.0.12077973"

    defaultConfig {
        applicationId = "org.abraxas.dr"
        minSdk = 26
        targetSdk = 35
        versionCode = 1
        versionName = "0.6.0"
        testInstrumentationRunner = "androidx.test.runner.AndroidJUnitRunner"
        ndk {
            abiFilters += listOf("arm64-v8a", "x86_64")
        }
        externalNativeBuild {
            cmake {
                arguments += listOf("-DABRAXAS_BUILD_JNI=ON", "-DABRAXAS_BUILD_TESTS=OFF", "-DANDROID_STL=c++_static")
                // the core's INTERFACE flags also set these; repeated here so no NDK default can re-enable FMA
                cppFlags += listOf("-ffp-contract=off", "-fno-fast-math")
            }
        }
    }

    externalNativeBuild {
        cmake {
            path = file("../../cpp/CMakeLists.txt")
            version = "3.22.1"
        }
    }

    buildTypes {
        release {
            isMinifyEnabled = false
        }
    }
    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }
    kotlinOptions {
        jvmTarget = "17"
    }
    testOptions {
        unitTests.all {
            // AND-03: the JVM test parses the C++ header and compares the layout constants
            it.systemProperty("abraxas.engineHeader", file("../../cpp/include/abraxas/engine.hpp").absolutePath)
            it.systemProperty("abraxas.goldenDir", file("../../tests/golden").absolutePath)
        }
    }
}

// The replay trace is the committed golden fixture (tests/golden), copied into the APK assets at build time
// under assets/replay/ (and the rung-3 set tests/golden/ml under assets/replay/ml/), so the repository holds one copy
// and the asset always matches its source (RPL-04).
abstract class CopyReplayAssets : DefaultTask() {
    @get:InputDirectory
    abstract val goldenDir: DirectoryProperty

    @get:OutputDirectory
    abstract val outputDir: DirectoryProperty

    @TaskAction
    fun copy() {
        val out = outputDir.get().asFile.resolve("replay")
        out.deleteRecursively()
        out.mkdirs()
        goldenDir.get().asFile.listFiles()!!.filter { it.isFile }.forEach { it.copyTo(out.resolve(it.name), overwrite = true) }
        val ml = goldenDir.get().asFile.resolve("ml")
        if (ml.isDirectory) {
            out.resolve("ml").mkdirs()
            // features.csv only feeds the host C++ feature test; the device replay needs the run and the golden model
            ml.listFiles()!!.filter { it.isFile && it.name != "features.csv" }
                .forEach { it.copyTo(out.resolve("ml").resolve(it.name), overwrite = true) }
        }
    }
}

// The ML speed model is never committed (models/ is gitignored). At build time the ABXM asset is taken from
// models/speed_q.abxm (`python -m abraxas export-model-asset`), or exported from models/speed_q.npz when the Gradle
// property abraxas.python names a Python with the abraxas package. Without either the APK has no model and the app
// runs with "ML: off" (rung 3 = rung 2), so CI and fresh clones still build.
abstract class ModelAsset : DefaultTask() {
    @get:InputFiles
    abstract val modelFiles: ConfigurableFileCollection  // speed_q.abxm, speed_q.npz (either may be missing)

    @get:Input
    @get:Optional
    abstract val python: Property<String>

    @get:Internal
    abstract val repoRoot: DirectoryProperty

    @get:OutputDirectory
    abstract val outputDir: DirectoryProperty

    @get:Inject
    abstract val execOps: ExecOperations

    @TaskAction
    fun generate() {
        val out = outputDir.get().asFile.resolve("ml")
        out.deleteRecursively()
        out.mkdirs()
        val target = out.resolve("speed_q.abxm")
        val (abxm, npz) = modelFiles.files.sortedBy { it.name }.let { it[0] to it[1] }
        val py = python.orNull
        val stale = npz.isFile && (!abxm.isFile || abxm.lastModified() < npz.lastModified())
        when {
            stale && py != null -> {
                execOps.exec {
                    workingDir = repoRoot.get().asFile
                    commandLine(py, "-m", "abraxas", "export-model-asset", "--model", npz.absolutePath, "--out", target.absolutePath)
                }
                logger.lifecycle("ML model asset exported from ${npz.name} (${target.length()} bytes)")
            }
            abxm.isFile -> {
                if (stale) logger.warn("models/speed_q.abxm is older than speed_q.npz; set -Pabraxas.python=... to re-export")
                abxm.copyTo(target, overwrite = true)
                logger.lifecycle("ML model asset packaged from ${abxm.name} (${target.length()} bytes)")
            }
            else -> logger.warn("no ML model in models/: the APK runs with ML off (rung 3 = rung 2)")
        }
    }
}

val modelAsset = tasks.register<ModelAsset>("modelAsset") {
    val models = rootProject.layout.projectDirectory.dir("../models")
    modelFiles.from(models.file("speed_q.abxm"), models.file("speed_q.npz"))
    python.set(providers.gradleProperty("abraxas.python"))
    repoRoot.set(rootProject.layout.projectDirectory.dir(".."))
}

val copyReplayAssets = tasks.register<CopyReplayAssets>("copyReplayAssets") {
    goldenDir.set(rootProject.layout.projectDirectory.dir("../tests/golden"))
}

androidComponents {
    onVariants { variant ->
        variant.sources.assets?.addGeneratedSourceDirectory(copyReplayAssets, CopyReplayAssets::outputDir)
        variant.sources.assets?.addGeneratedSourceDirectory(modelAsset, ModelAsset::outputDir)
    }
}

dependencies {
    testImplementation("junit:junit:4.13.2")
    androidTestImplementation("androidx.test:runner:1.6.2")
    androidTestImplementation("androidx.test.ext:junit:1.2.1")
}
