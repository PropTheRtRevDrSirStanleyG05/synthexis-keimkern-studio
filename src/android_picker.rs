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
