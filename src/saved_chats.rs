use serde::{Deserialize, Serialize};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

const ARCHIVE_VERSION: u32 = 1;
pub const MAX_SAVED_SESSIONS: usize = 20;
pub const MAX_TURNS_PER_SESSION: usize = 50;
pub const MAX_MESSAGE_BYTES: usize = 8 * 1024;
const MAX_ARCHIVE_BYTES: u64 = 18 * 1024 * 1024;
const MAX_TITLE_BYTES: usize = 96;
const MAX_SESSION_ID_BYTES: usize = 128;
static NEXT_SESSION_ID: AtomicU64 = AtomicU64::new(0);

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct ChatTurn {
    pub user: String,
    pub assistant: String,
    pub mode: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct SavedChatSession {
    pub id: String,
    pub title: String,
    pub updated_at: u64,
    pub turns: Vec<ChatTurn>,
}

#[derive(Debug, Serialize, Deserialize)]
struct ChatArchive {
    version: u32,
    sessions: Vec<SavedChatSession>,
}

pub fn new_session(title: &str) -> SavedChatSession {
    let now = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default();
    let sequence = NEXT_SESSION_ID.fetch_add(1, Ordering::Relaxed);
    SavedChatSession {
        id: format!("{:x}-{:x}-{:x}", now.as_nanos(), std::process::id(), sequence),
        title: bounded_text(title, MAX_TITLE_BYTES),
        updated_at: now.as_secs(),
        turns: Vec::new(),
    }
}

pub fn title_from_prompt(prompt: &str) -> String {
    let one_line = prompt.split_whitespace().collect::<Vec<_>>().join(" ");
    if one_line.is_empty() {
        "New chat".to_string()
    } else {
        bounded_text(&one_line, 64)
    }
}

pub fn default_store_path() -> Option<PathBuf> {
    #[cfg(target_os = "windows")]
    {
        return std::env::var_os("APPDATA")
            .map(PathBuf::from)
            .map(|root| root.join("SynthexisKeimKernStudio").join("chats.json"));
    }

    #[cfg(target_os = "macos")]
    {
        return std::env::var_os("HOME").map(PathBuf::from).map(|root| {
            root.join("Library")
                .join("Application Support")
                .join("SynthexisKeimKernStudio")
                .join("chats.json")
        });
    }

    #[cfg(target_os = "android")]
    {
        return std::env::var_os("HOME")
            .map(PathBuf::from)
            .or_else(|| Some(PathBuf::from("/data/user/0/com.synthexis.keimkernstudio/files")))
            .map(|root| root.join(".synthexis").join("chats.json"));
    }

    #[cfg(all(unix, not(target_os = "macos"), not(target_os = "android")))]
    {
        if let Some(root) = std::env::var_os("XDG_DATA_HOME") {
            return Some(PathBuf::from(root)
                .join("synthexis-keimkern-studio")
                .join("chats.json"));
        }
        return std::env::var_os("HOME").map(PathBuf::from).map(|root| {
            root.join(".local")
                .join("share")
                .join("synthexis-keimkern-studio")
                .join("chats.json")
        });
    }

    #[allow(unreachable_code)]
    None
}

pub fn load_default() -> (Option<PathBuf>, Vec<SavedChatSession>, String) {
    let Some(path) = default_store_path() else {
        return (
            None,
            Vec::new(),
            "Saved chat storage is unavailable; chats will remain in memory for this run.".into(),
        );
    };
    if !path.exists() {
        return (
            Some(path),
            Vec::new(),
            "Chats are saved locally on this device.".into(),
        );
    }
    match load(&path) {
        Ok(sessions) => (
            Some(path),
            sessions,
            "Chats are saved locally on this device.".into(),
        ),
        Err(error) => (
            Some(path),
            Vec::new(),
            format!("Saved chats could not be loaded: {error}"),
        ),
    }
}

pub fn load(path: &Path) -> Result<Vec<SavedChatSession>, String> {
    let metadata = fs::metadata(path).map_err(|error| error.to_string())?;
    if metadata.len() > MAX_ARCHIVE_BYTES {
        return Err(format!(
            "archive is {} bytes; the maximum is {} bytes",
            metadata.len(),
            MAX_ARCHIVE_BYTES
        ));
    }
    let bytes = fs::read(path).map_err(|error| error.to_string())?;
    let mut archive: ChatArchive =
        serde_json::from_slice(&bytes).map_err(|error| format!("invalid archive: {error}"))?;
    if archive.version != ARCHIVE_VERSION {
        return Err(format!("unsupported archive version {}", archive.version));
    }
    Ok(normalize_sessions(archive.sessions))
}

pub fn save(path: &Path, sessions: &[SavedChatSession]) -> Result<(), String> {
    let archive = ChatArchive {
        version: ARCHIVE_VERSION,
        sessions: normalize_sessions(sessions.to_vec()),
    };
    let bytes = serde_json::to_vec_pretty(&archive).map_err(|error| error.to_string())?;
    if bytes.len() as u64 > MAX_ARCHIVE_BYTES {
        return Err(format!(
            "saved conversations exceed the {} MiB local archive limit",
            MAX_ARCHIVE_BYTES / (1024 * 1024)
        ));
    }
    crate::atomic_file::write_atomic(path, &bytes).map_err(|error| error.to_string())
}

pub fn normalize_sessions(mut sessions: Vec<SavedChatSession>) -> Vec<SavedChatSession> {
    for session in &mut sessions {
        session.id = bounded_text(&session.id, MAX_SESSION_ID_BYTES);
        session.title = bounded_text(&session.title, MAX_TITLE_BYTES);
        if session.title.trim().is_empty() {
            session.title = "New chat".into();
        }
        if session.turns.len() > MAX_TURNS_PER_SESSION {
            let drop_count = session.turns.len() - MAX_TURNS_PER_SESSION;
            session.turns.drain(..drop_count);
        }
        for turn in &mut session.turns {
            turn.user = bounded_text(&turn.user, MAX_MESSAGE_BYTES);
            turn.assistant = bounded_text(&turn.assistant, MAX_MESSAGE_BYTES);
            turn.mode = if turn.mode == "code" { "code" } else { "ask" }.into();
        }
    }
    sessions.sort_by(|left, right| {
        right
            .updated_at
            .cmp(&left.updated_at)
            .then_with(|| right.id.cmp(&left.id))
    });
    sessions.truncate(MAX_SAVED_SESSIONS);
    sessions
}

pub fn bounded_text(text: &str, max_bytes: usize) -> String {
    if max_bytes == 0 {
        return String::new();
    }
    if text.len() <= max_bytes {
        return text.to_string();
    }
    if max_bytes < '…'.len_utf8() {
        return text
            .chars()
            .scan(0usize, |used, ch| {
                let next = *used + ch.len_utf8();
                if next <= max_bytes {
                    *used = next;
                    Some(ch)
                } else {
                    None
                }
            })
            .collect();
    }
    let mut end = max_bytes.saturating_sub('…'.len_utf8());
    while !text.is_char_boundary(end) {
        end = end.saturating_sub(1);
    }
    format!("{}…", &text[..end])
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU64, Ordering};

    static NEXT_TEST_ID: AtomicU64 = AtomicU64::new(0);

    fn temp_archive() -> PathBuf {
        std::env::temp_dir().join(format!(
            "synthexis-chats-{}-{}.json",
            std::process::id(),
            NEXT_TEST_ID.fetch_add(1, Ordering::Relaxed)
        ))
    }

    #[test]
    fn archive_round_trip_preserves_multiple_sessions_and_turns() {
        let path = temp_archive();
        let mut first = new_session("How does this work?");
        first.turns.push(ChatTurn {
            user: "Explain the local flow".into(),
            assistant: "It stays on device.".into(),
            mode: "ask".into(),
        });
        let second = new_session("Refactor this module");
        save(&path, &[first.clone(), second.clone()]).unwrap();
        let loaded = load(&path).unwrap();
        assert_eq!(loaded.len(), 2);
        assert!(loaded.contains(&first));
        assert!(loaded.contains(&second));
        fs::remove_file(path).unwrap();
    }

    #[test]
    fn bounded_text_never_exceeds_the_byte_limit_or_splits_utf8() {
        for limit in 0..=8 {
            let bounded = bounded_text("éclair", limit);
            assert!(bounded.len() <= limit);
            assert!(bounded.is_char_boundary(bounded.len()));
        }
        assert_ne!(new_session("one").id, new_session("two").id);
    }

    #[test]
    fn archive_normalization_bounds_sessions_turns_and_utf8_text() {
        let mut session = new_session(&"title".repeat(40));
        session.updated_at = 10;
        session.turns = (0..MAX_TURNS_PER_SESSION + 3)
            .map(|index| ChatTurn {
                user: format!("request {index}"),
                assistant: "é".repeat(MAX_MESSAGE_BYTES),
                mode: "unknown".into(),
            })
            .collect();
        let normalized = normalize_sessions(vec![session]);
        assert_eq!(normalized[0].turns.len(), MAX_TURNS_PER_SESSION);
        assert!(normalized[0].title.len() <= MAX_TITLE_BYTES);
        assert!(normalized[0].turns[0].assistant.len() <= MAX_MESSAGE_BYTES);
        assert!(normalized[0].turns[0].assistant.is_char_boundary(
            normalized[0].turns[0].assistant.len()
        ));
        assert_eq!(normalized[0].turns[0].mode, "ask");
    }
}
