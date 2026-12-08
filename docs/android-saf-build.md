# Android APK and Storage Access Framework

## Platform implementation

The Android target uses eframe's `android-native-activity` backend and a Rust `cdylib` entry point in `src/lib.rs`. The desktop executable remains a thin wrapper in `src/main.rs`. The Android-only JNI bridge in `src/android_picker.rs` calls `android/src/com/synthexis/keimkernstudio/SafActivity.java`; desktop file dialogs remain on `rfd` behind non-Android target configuration.

`SafActivity` launches Android's system document UI with `ACTION_OPEN_DOCUMENT` for a file, `ACTION_OPEN_DOCUMENT` with multi-select for files, `ACTION_OPEN_DOCUMENT_TREE` for a folder, and `ACTION_CREATE_DOCUMENT` to export the paired-media manifest. Because the existing Rust data paths consume filesystem paths rather than `content://` URIs, imported documents are copied through `ContentResolver` into app-private storage and the returned private paths are sent to Rust asynchronously. Folder imports preserve a local tree. Manifest exports are written through the selected provider URI and also get a local app-private backup; media files are not exported with the manifest.

Imports are bounded: at most 64 separately selected documents, 512 MiB per file, and 1 GiB total; a folder import is limited to 2,500 items and depth 24. Partial files are deleted on failed copies. The manifest export is limited to 1 MiB. These bounds reduce accidental disk exhaustion but are not a substitute for runtime testing against every document provider.

The desktop isolated project runner and paired-media training controls are deliberately unavailable on Android in this build. The runner expects desktop tools such as Cargo, TypeScript/Node, and browser tooling; paired-media decoding depends on desktop `ffmpeg`/`ffprobe`, which are not bundled. Android image formats supported by the existing Rust image path are separate from those unsupported audio/video decoder flows. The model and training code remain bounded CPU prototypes, not a completed general-purpose language model or full canonical Chimera implementation.

## Build and package notes

The application ID is `com.synthexis.keimkernstudio`, with minimum SDK 23 and target SDK 34. The corrected local candidate is arm64-v8a only. It contains a DEX-compiled `SafActivity`, the fresh Android Rust library, and the NativeActivity manifest entry. The source package does not include a complete Gradle project or one-command Android release script; building it requires the Android SDK/NDK, JDK, Rust Android target, `cargo-apk`, D8, `zipalign`, and `apksigner`.

`cargo apk check` passed, and the optimized arm64 Rust library was built with `cargo apk build --release --lib --target aarch64-linux-android`. Cargo-apk stopped before making a release APK because no release keystore is configured. For the local validation candidate, `SafActivity.java` was compiled against Android API 34 with Java 8 compatibility (`javac --release 8 -classpath android.jar`), converted with D8 for minimum API 23, and assembled with the compiled manifest and fresh native library. The APK was aligned with `zipalign` and signed using a temporary Android Debug certificate. This debug APK is not production-signed, is marked debuggable, and is not store-ready.

The candidate is `Synthexis-KeimKern-Studio-0.1.0-android-arm64-debug.apk`; its SHA-256 is `4b933514e77ce5a135df9a9995d125e5b8ebbef6d3253accd881c9da774de9e4`. The signer is `CN=Android Debug, O=Android, C=US`, certificate SHA-256 `5e5af9096837e77f2e08d27093bd667d73e950fe19554131c2ff03bccd74c220`. The fresh arm64 library embedded in it has SHA-256 `b81b196c1f987c9bc32e67c814504eedf11ca4b7dcba5added1593960ccb6ab2`.

Package checks passed for APK archive integrity and alignment, application ID, SDK levels, activity metadata, DEX contents, arm64 native library, and Java/Rust JNI method descriptors and exported symbols. `apksigner` verified v1, v2, and v3 signatures; `aapt` inspected the compiled manifest and package metadata. These are structural and native-linkage checks, not live device behavior. `adb devices -l` returned no attached emulator or device, so installation, rendering, picker interaction, and training on hardware remain unverified.

## References

- [Android Storage Access Framework: Open files using the SAF](https://developer.android.com/guide/topics/providers/document-provider) — picker actions, document providers, and URI-based access.
- [Android: Access documents and other files from shared storage](https://developer.android.com/training/data-storage/shared/documents-files) — system picker access patterns.
- [eframe 0.31.1 documentation](https://docs.rs/eframe/0.31.1/eframe/) — includes the `android-native-activity` feature.
