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
// under assets/replay/, so the repository holds one copy and the asset always matches its source (RPL-04).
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
    }
}

val copyReplayAssets = tasks.register<CopyReplayAssets>("copyReplayAssets") {
    goldenDir.set(rootProject.layout.projectDirectory.dir("../tests/golden"))
}

androidComponents {
    onVariants { variant ->
        variant.sources.assets?.addGeneratedSourceDirectory(copyReplayAssets, CopyReplayAssets::outputDir)
    }
}

dependencies {
    testImplementation("junit:junit:4.13.2")
    androidTestImplementation("androidx.test:runner:1.6.2")
    androidTestImplementation("androidx.test.ext:junit:1.2.1")
}
