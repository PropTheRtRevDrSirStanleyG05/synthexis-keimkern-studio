use std::path::PathBuf;
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{mpsc, Mutex, OnceLock};

use android_activity::AndroidApp;
use jni::errors::ThrowRuntimeExAndDefault;
use jni::objects::{JClass, JObject, JString, JValue};
use jni::sys::jint;
use jni::{jni_sig, jni_str, EnvUnowned, JavaVM};

pub const MODE_FILE: i32 = 0;
pub const MODE_FILES: i32 = 1;
pub const MODE_TREE: i32 = 2;
pub const MODE_SAVE: i32 = 3;
pub const MODE_CREATE_TREE: i32 = 4;

static APP: OnceLock<AndroidApp> = OnceLock::new();
static NEXT_REQUEST_ID: AtomicU32 = AtomicU32::new(1);
static PENDING: OnceLock<
    Mutex<std::collections::HashMap<i32, mpsc::Sender<Result<Vec<PathBuf>, String>>>>,
> = OnceLock::new();

fn pending(
) -> &'static Mutex<std::collections::HashMap<i32, mpsc::Sender<Result<Vec<PathBuf>, String>>>> {
    PENDING.get_or_init(|| Mutex::new(std::collections::HashMap::new()))
}

pub fn install(app: AndroidApp) {
    let _ = APP.set(app);
}

#[derive(Clone, Debug)]
pub struct PickerRequest {
    pub mode: i32,
    pub mime_types: String,
    pub allow_multiple: bool,
    pub title: String,
    pub suggested_name: String,
    pub destination_directory: String,
    pub save_payload: String,
    pub backup_path: String,
}

pub fn start_picker(
    request: PickerRequest,
) -> Result<mpsc::Receiver<Result<Vec<PathBuf>, String>>, String> {
    let app = APP
        .get()
        .ok_or_else(|| "Android picker bridge is not initialized yet.".to_owned())?;
    let request_id = ((NEXT_REQUEST_ID.fetch_add(1, Ordering::Relaxed) % 60_000) + 1) as i32;
    let (sender, receiver) = mpsc::channel();
    pending()
        .lock()
        .map_err(|_| "Android picker request map is unavailable.".to_owned())?
        .insert(request_id, sender);

    let vm = unsafe { JavaVM::from_raw(app.vm_as_ptr().cast()) };
    let raw_activity = app.activity_as_ptr() as jni::sys::jobject;
    let result = vm.attach_current_thread(|env| -> jni::errors::Result<()> {
        let activity = unsafe { env.as_cast_raw::<JObject>(&raw_activity)? };
        let mime_types = env.new_string(&request.mime_types)?;
        let title = env.new_string(&request.title)?;
        let suggested_name = env.new_string(&request.suggested_name)?;
        let destination = env.new_string(&request.destination_directory)?;
        let save_payload = env.new_string(&request.save_payload)?;
        let backup_path = env.new_string(&request.backup_path)?;
        env.call_method(
            &activity,
            jni_str!("requestSafSelection"),
            jni_sig!("(IILjava/lang/String;ZLjava/lang/String;Ljava/lang/String;Ljava/lang/String;Ljava/lang/String;Ljava/lang/String;)V"),
            &[
                JValue::Int(request_id),
                JValue::Int(request.mode),
                JValue::Object(&mime_types),
                JValue::Bool(request.allow_multiple),
                JValue::Object(&title),
                JValue::Object(&suggested_name),
                JValue::Object(&destination),
                JValue::Object(&save_payload),
                JValue::Object(&backup_path),
            ],
        )?;
        Ok(())
    });

    if let Err(error) = result {
        if let Ok(mut map) = pending().lock() {
            map.remove(&request_id);
        }
        return Err(format!("Could not launch Android document picker: {error}"));
    }
    Ok(receiver)
}

pub struct CraftAnythingFileDialog;

impl craft_anything_ui_egui::AndroidFileDialog for CraftAnythingFileDialog {
    fn pick(&self, pick: craft_anything_ui_egui::Pick) -> Result<Vec<PathBuf>, String> {
        use craft_anything_ui_egui::Pick;

        let (mode, mime_types, allow_multiple, title) = match pick {
            Pick::OpenFile => (MODE_FILE, "*/*", false, "Open an app or file"),
            Pick::TargetFile => (MODE_FILE, "*/*", false, "Pick the app, game or file to rebuild"),
            Pick::AgentProgram => (MODE_FILE, "*/*", false, "Where is the program?"),
            Pick::Pictures => (MODE_FILES, "image/*", true, "Pictures of the original"),
            Pick::Attach => (MODE_FILES, "image/*,video/*", true, "Attach pictures or videos"),
            Pick::OpenFolder => (MODE_TREE, "*/*", false, "Open a folder or app bundle"),
            Pick::GhidraDir => (MODE_TREE, "*/*", false, "Where is Ghidra installed?"),
            Pick::TargetFolder => (MODE_TREE, "*/*", false, "Pick the app or game folder"),
            Pick::ProjectsDir => (MODE_TREE, "*/*", false, "Where should new projects go?"),
            Pick::ProjectFolder => (MODE_TREE, "*/*", false, "Pick the folder for this project"),
            Pick::OwnProject => (MODE_TREE, "*/*", false, "Pick your project's folder"),
            Pick::ExtraProjectsDir => (MODE_TREE, "*/*", false, "Pick a folder with projects in it"),
            Pick::GameFolder => (MODE_TREE, "*/*", false, "Pick the game's folder"),
            Pick::SavePicture => {
                return Err("Saving a generated picture through this Craft Anything action is not available on Android.".into());
            }
        };
        let receiver = start_picker(PickerRequest {
            mode,
            mime_types: mime_types.into(),
            allow_multiple,
            title: title.into(),
            suggested_name: String::new(),
            destination_directory: String::new(),
            save_payload: String::new(),
            backup_path: String::new(),
        })?;
        receiver
            .recv()
            .map_err(|_| "The Android document picker stopped before returning a result.".to_owned())?
    }

    fn save_text(
        &self,
        title: &str,
        file_name: &str,
        mime_type: &str,
        content: &str,
    ) -> Result<Option<PathBuf>, String> {
        let receiver = start_picker(PickerRequest {
            mode: MODE_SAVE,
            mime_types: mime_type.into(),
            allow_multiple: false,
            title: title.into(),
            suggested_name: file_name.into(),
            destination_directory: String::new(),
            save_payload: content.into(),
            backup_path: String::new(),
        })?;
        let result = receiver
            .recv()
            .map_err(|_| "The Android document picker stopped before saving the report.".to_owned())?;
        Ok(result?.into_iter().next())
    }
}

#[no_mangle]
pub extern "system" fn Java_com_synthexis_keimkernstudio_SafActivity_onSafResult<'local>(
    mut unowned_env: EnvUnowned<'local>,
    _class: JClass<'local>,
    request_id: jint,
    paths_json: JString<'local>,
    error: JString<'local>,
) {
    unowned_env
        .with_env(|env| -> jni::errors::Result<()> {
            let error_text = error.try_to_string(env)?;
            let result = if !error_text.is_empty() {
                Err(error_text)
            } else {
                let paths_text = paths_json.try_to_string(env)?;
                match serde_json::from_str::<Vec<String>>(&paths_text) {
                    Ok(paths) => Ok(paths.into_iter().map(PathBuf::from).collect()),
                    Err(parse_error) => Err(format!(
                        "Android picker returned invalid path data: {parse_error}"
                    )),
                }
            };
            if let Ok(mut map) = pending().lock() {
                if let Some(sender) = map.remove(&request_id) {
                    let _ = sender.send(result);
                }
            }
            Ok(())
        })
        .resolve::<ThrowRuntimeExAndDefault>();
}
