//! Crash-safe, single-process JSON storage for local chat transcripts.

use kaplumba_chat_protocol::{
    CHAT_SCHEMA_VERSION, ChatRecord, ChatSummary, MessageRecord, SamplingSettings, TurnStatus,
    validate_title,
};
use std::fs::{self, File, OpenOptions};
use std::io::{self, BufReader, Read, Write};
use std::path::{Path, PathBuf};
use thiserror::Error;
use uuid::Uuid;

#[derive(Debug, Error)]
pub enum StoreError {
    #[error("chat {0} was not found")]
    NotFound(String),
    #[error("chat revision conflict: expected {expected}, found {actual}")]
    Conflict { expected: u64, actual: u64 },
    #[error("chat storage is already in use by another Kaplumba server")]
    AlreadyInUse,
    #[error("chat storage I/O failed: {0}")]
    Io(#[from] io::Error),
    #[error("chat record is invalid: {0}")]
    Invalid(String),
    #[error("chat JSON is invalid: {0}")]
    Json(#[from] serde_json::Error),
}

/// Holds a nonblocking advisory process lock for the lifetime of the store.
pub struct ChatStore {
    root: PathBuf,
    lock: File,
}

impl ChatStore {
    pub fn open(root: impl AsRef<Path>) -> Result<Self, StoreError> {
        let root = root.as_ref().to_path_buf();
        fs::create_dir_all(root.join("quarantine"))?;
        let lock = OpenOptions::new()
            .create(true)
            .truncate(false)
            .read(true)
            .write(true)
            .open(root.join(".lock"))?;
        // SAFETY: `lock` remains open for the ChatStore lifetime and `flock`
        // only mutates the advisory lock state of this descriptor.
        let result = unsafe {
            libc::flock(
                std::os::fd::AsRawFd::as_raw_fd(&lock),
                libc::LOCK_EX | libc::LOCK_NB,
            )
        };
        if result != 0 {
            let error = io::Error::last_os_error();
            if error.kind() == io::ErrorKind::WouldBlock {
                return Err(StoreError::AlreadyInUse);
            }
            return Err(StoreError::Io(error));
        }
        let store = Self { root, lock };
        store.recover()?;
        Ok(store)
    }

    pub fn create(
        &self,
        now_ms: u64,
        model_fingerprint: String,
        tokenizer_fingerprint: String,
    ) -> Result<ChatRecord, StoreError> {
        let record = ChatRecord {
            schema_version: CHAT_SCHEMA_VERSION,
            id: Uuid::new_v4().to_string(),
            revision: 1,
            title: "New chat".into(),
            title_is_user_set: false,
            created_at_ms: now_ms,
            updated_at_ms: now_ms,
            model_fingerprint,
            tokenizer_fingerprint,
            system_prompt: String::new(),
            system_prompt_locked: false,
            settings: SamplingSettings::default(),
            messages: Vec::new(),
            turns: Vec::new(),
        };
        self.write(&record)?;
        Ok(record)
    }

    pub fn get(&self, id: &str) -> Result<ChatRecord, StoreError> {
        let path = self.chat_path(id)?;
        let mut file = File::open(&path).map_err(|error| {
            if error.kind() == io::ErrorKind::NotFound {
                StoreError::NotFound(id.to_owned())
            } else {
                StoreError::Io(error)
            }
        })?;
        let mut json = String::new();
        file.read_to_string(&mut json)?;
        let record: ChatRecord = serde_json::from_str(&json)?;
        if record.id != id {
            return Err(StoreError::Invalid(
                "filename and chat ID do not match".into(),
            ));
        }
        if record.schema_version != CHAT_SCHEMA_VERSION || record.revision == 0 {
            return Err(StoreError::Invalid(format!(
                "unsupported chat schema or revision: schema {}, revision {}",
                record.schema_version, record.revision
            )));
        }
        validate_title(&record.title).map_err(|error| StoreError::Invalid(error.to_string()))?;
        Ok(record)
    }

    pub fn list(&self) -> Result<Vec<ChatRecord>, StoreError> {
        let mut records = Vec::new();
        for entry in fs::read_dir(&self.root)? {
            let entry = entry?;
            let path = entry.path();
            if path.extension().is_some_and(|ext| ext == "json") {
                let id = path
                    .file_stem()
                    .and_then(|stem| stem.to_str())
                    .ok_or_else(|| {
                        StoreError::Invalid("chat filename is not valid UTF-8".into())
                    })?;
                match self.get(id) {
                    Ok(record) => records.push(record),
                    Err(StoreError::Json(_) | StoreError::Invalid(_)) => {
                        self.quarantine_file(&path)?;
                    }
                    Err(error) => return Err(error),
                }
            }
        }
        records.sort_by(|a, b| b.updated_at_ms.cmp(&a.updated_at_ms).then(a.id.cmp(&b.id)));
        Ok(records)
    }

    /// Read sidebar metadata without allocating transcript message or turn trees.
    pub fn list_summaries(&self) -> Result<Vec<ChatSummary>, StoreError> {
        #[derive(serde::Deserialize)]
        struct SummaryFile {
            schema_version: u32,
            id: String,
            revision: u64,
            title: String,
            created_at_ms: u64,
            updated_at_ms: u64,
        }

        let mut summaries = Vec::new();
        for entry in fs::read_dir(&self.root)? {
            let entry = entry?;
            let path = entry.path();
            if !path.extension().is_some_and(|ext| ext == "json") {
                continue;
            }
            let id = path
                .file_stem()
                .and_then(|stem| stem.to_str())
                .ok_or_else(|| StoreError::Invalid("chat filename is not valid UTF-8".into()))?;
            let parsed = (|| {
                let file = File::open(&path)?;
                let record: SummaryFile = match serde_json::from_reader(BufReader::new(file)) {
                    Ok(record) => record,
                    Err(error) if error.is_io() => {
                        let kind = error.io_error_kind().unwrap_or(io::ErrorKind::Other);
                        return Err(StoreError::Io(io::Error::new(kind, error)));
                    }
                    Err(error) => return Err(StoreError::Json(error)),
                };
                if record.id != id {
                    return Err(StoreError::Invalid(
                        "filename and chat ID do not match".into(),
                    ));
                }
                if record.schema_version != CHAT_SCHEMA_VERSION || record.revision == 0 {
                    return Err(StoreError::Invalid(format!(
                        "unsupported chat schema or revision: schema {}, revision {}",
                        record.schema_version, record.revision
                    )));
                }
                validate_title(&record.title)
                    .map_err(|error| StoreError::Invalid(error.to_string()))?;
                Ok(ChatSummary {
                    id: record.id,
                    revision: record.revision,
                    title: record.title,
                    created_at_ms: record.created_at_ms,
                    updated_at_ms: record.updated_at_ms,
                })
            })();
            match parsed {
                Ok(summary) => summaries.push(summary),
                Err(StoreError::Json(_) | StoreError::Invalid(_)) => self.quarantine_file(&path)?,
                Err(error) => return Err(error),
            }
        }
        summaries.sort_by(|a, b| b.updated_at_ms.cmp(&a.updated_at_ms).then(a.id.cmp(&b.id)));
        Ok(summaries)
    }

    /// Replace one record only if the caller's revision is still current.
    pub fn update(
        &self,
        mut record: ChatRecord,
        expected_revision: u64,
        now_ms: u64,
        top_k_limit: u32,
        context_limit: u32,
    ) -> Result<ChatRecord, StoreError> {
        let current = self.get(&record.id)?;
        if current.revision != expected_revision {
            return Err(StoreError::Conflict {
                expected: expected_revision,
                actual: current.revision,
            });
        }
        record.revision = current
            .revision
            .checked_add(1)
            .ok_or_else(|| StoreError::Invalid("chat revision exhausted".into()))?;
        record.created_at_ms = current.created_at_ms;
        record.updated_at_ms = now_ms;
        record
            .validate(top_k_limit, context_limit)
            .map_err(|error| StoreError::Invalid(error.to_string()))?;
        self.write(&record)?;
        Ok(record)
    }

    pub fn rename(
        &self,
        id: &str,
        title: &str,
        expected_revision: u64,
        now_ms: u64,
    ) -> Result<ChatRecord, StoreError> {
        validate_title(title).map_err(|error| StoreError::Invalid(error.to_string()))?;
        let mut record = self.get(id)?;
        if record.revision != expected_revision {
            return Err(StoreError::Conflict {
                expected: expected_revision,
                actual: record.revision,
            });
        }
        record.title = title.to_owned();
        record.title_is_user_set = true;
        record.revision = record
            .revision
            .checked_add(1)
            .ok_or_else(|| StoreError::Invalid("chat revision exhausted".into()))?;
        record.updated_at_ms = now_ms;
        self.write(&record)?;
        Ok(record)
    }

    pub fn delete(&self, id: &str, expected_revision: u64) -> Result<(), StoreError> {
        let record = self.get(id)?;
        if record.revision != expected_revision {
            return Err(StoreError::Conflict {
                expected: expected_revision,
                actual: record.revision,
            });
        }
        fs::remove_file(self.chat_path(id)?)?;
        sync_directory(&self.root)?;
        Ok(())
    }

    /// Update a streamed partial response by atomically replacing its snapshot.
    pub fn checkpoint(&self, record: &ChatRecord) -> Result<(), StoreError> {
        self.write(record)
    }

    fn chat_path(&self, id: &str) -> Result<PathBuf, StoreError> {
        if id.len() != 36 || !id.bytes().all(|b| b.is_ascii_hexdigit() || b == b'-') {
            return Err(StoreError::Invalid("chat ID is not a UUID".into()));
        }
        Ok(self.root.join(format!("{id}.json")))
    }

    fn write(&self, record: &ChatRecord) -> Result<(), StoreError> {
        let destination = self.chat_path(&record.id)?;
        let temp = self
            .root
            .join(format!(".{}.{}.tmp", record.id, Uuid::new_v4()));
        let result = (|| {
            let mut file = OpenOptions::new()
                .create_new(true)
                .write(true)
                .open(&temp)?;
            serde_json::to_writer(&mut file, record)?;
            file.write_all(b"\n")?;
            file.sync_all()?;
            fs::rename(&temp, &destination)?;
            sync_directory(&self.root)?;
            Ok::<_, StoreError>(())
        })();
        if result.is_err() {
            let _ = fs::remove_file(temp);
        }
        result
    }

    fn recover(&self) -> Result<(), StoreError> {
        for entry in fs::read_dir(&self.root)? {
            let entry = entry?;
            let path = entry.path();
            let name = entry.file_name();
            let name = name.to_string_lossy();
            if name.starts_with('.') && name.ends_with(".tmp") {
                fs::remove_file(path)?;
            } else if path.extension().is_some_and(|ext| ext == "json") {
                let id = path
                    .file_stem()
                    .and_then(|stem| stem.to_str())
                    .unwrap_or_default();
                match self.get(id) {
                    Ok(mut record) => {
                        let mut changed = false;
                        for turn in &mut record.turns {
                            if matches!(turn.status, TurnStatus::Pending | TurnStatus::Running) {
                                turn.status = TurnStatus::Interrupted;
                                turn.end_reason = Some("server_restarted".into());
                                changed = true;
                            }
                        }
                        if changed {
                            record.revision = record.revision.saturating_add(1);
                            self.write(&record)?;
                        }
                    }
                    Err(StoreError::Json(_) | StoreError::Invalid(_)) => {
                        self.quarantine_file(&path)?
                    }
                    Err(error) => return Err(error),
                }
            }
        }
        sync_directory(&self.root)?;
        Ok(())
    }

    fn quarantine_file(&self, path: &Path) -> Result<(), StoreError> {
        let name = path
            .file_name()
            .ok_or_else(|| StoreError::Invalid("invalid chat path".into()))?;
        let stamp = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap_or_default()
            .as_millis();
        let destination = self.root.join("quarantine").join(format!(
            "{}.{}.invalid",
            name.to_string_lossy(),
            stamp
        ));
        fs::rename(path, destination)?;
        sync_directory(&self.root.join("quarantine"))?;
        sync_directory(&self.root)?;
        Ok(())
    }
}

impl Drop for ChatStore {
    fn drop(&mut self) {
        // SAFETY: this descriptor owns the advisory lock acquired in `open`.
        let _ = unsafe { libc::flock(std::os::fd::AsRawFd::as_raw_fd(&self.lock), libc::LOCK_UN) };
    }
}

fn sync_directory(path: &Path) -> io::Result<()> {
    File::open(path)?.sync_all()
}

pub fn append_message(record: &mut ChatRecord, message: MessageRecord) {
    record.messages.push(message);
    if !record.title_is_user_set && record.title == "New chat" {
        if let Some(first) = record
            .messages
            .iter()
            .find(|message| !message.content.trim().is_empty())
        {
            record.title = first
                .content
                .split_whitespace()
                .collect::<Vec<_>>()
                .join(" ")
                .chars()
                .take(60)
                .collect();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use kaplumba_chat_protocol::{Role, TurnRecord};

    fn open() -> (tempfile::TempDir, ChatStore) {
        let dir = tempfile::tempdir().unwrap();
        let store = ChatStore::open(dir.path()).unwrap();
        (dir, store)
    }

    fn create(store: &ChatStore) -> ChatRecord {
        store
            .create(10, "model-a".into(), "tokenizer-a".into())
            .unwrap()
    }

    #[test]
    fn creates_lists_sorts_renames_and_deletes_with_revision_checks() {
        let (_dir, store) = open();
        let old = create(&store);
        let new = store.create(20, "m".into(), "t".into()).unwrap();
        assert_eq!(
            store
                .list()
                .unwrap()
                .iter()
                .map(|r| r.id.as_str())
                .collect::<Vec<_>>(),
            [new.id.as_str(), old.id.as_str()]
        );
        let renamed = store.rename(&old.id, "Renamed", 1, 30).unwrap();
        assert_eq!(renamed.revision, 2);
        assert!(renamed.title_is_user_set);
        assert!(matches!(
            store.rename(&old.id, "Stale", 1, 31),
            Err(StoreError::Conflict {
                expected: 1,
                actual: 2
            })
        ));
        assert!(matches!(
            store.delete(&old.id, 1),
            Err(StoreError::Conflict { .. })
        ));
        store.delete(&old.id, 2).unwrap();
        assert!(matches!(store.get(&old.id), Err(StoreError::NotFound(_))));
    }

    #[test]
    fn sidebar_summaries_exclude_transcript_bodies_and_keep_sort_order() {
        let (_dir, store) = open();
        let mut older = create(&store);
        older.messages.push(MessageRecord {
            id: "large-message".into(),
            role: Role::Assistant,
            content: "private transcript body".repeat(100),
            token_ids: vec![1, 2, 3],
        });
        let older = store.update(older, 1, 15, 1024, 8192).unwrap();
        let newer = store
            .create(20, "model-b".into(), "tokenizer-b".into())
            .unwrap();

        let summaries = store.list_summaries().unwrap();
        assert_eq!(summaries.len(), 2);
        assert_eq!(summaries[0].id, newer.id);
        assert_eq!(summaries[1].id, older.id);
        let wire = serde_json::to_string(&summaries).unwrap();
        assert!(!wire.contains("private transcript body"));
        assert!(!wire.contains("token_ids"));
    }

    #[test]
    fn sidebar_summary_scan_quarantines_malformed_chat_files() {
        let (dir, store) = open();
        fs::write(dir.path().join("broken.json"), "{broken").unwrap();
        assert!(store.list_summaries().unwrap().is_empty());
        let quarantined = fs::read_dir(dir.path().join("quarantine")).unwrap().count();
        assert_eq!(quarantined, 1);
    }

    #[test]
    fn process_lock_is_exclusive_and_released_on_drop() {
        let dir = tempfile::tempdir().unwrap();
        let first = ChatStore::open(dir.path()).unwrap();
        assert!(matches!(
            ChatStore::open(dir.path()),
            Err(StoreError::AlreadyInUse)
        ));
        drop(first);
        assert!(ChatStore::open(dir.path()).is_ok());
    }

    #[test]
    fn unicode_title_uses_first_nonempty_message_and_preserves_user_rename() {
        let (_dir, store) = open();
        let mut record = create(&store);
        append_message(
            &mut record,
            MessageRecord {
                id: "m1".into(),
                role: Role::User,
                content: "  \n  ".into(),
                token_ids: vec![],
            },
        );
        append_message(
            &mut record,
            MessageRecord {
                id: "m2".into(),
                role: Role::User,
                content: "  界 🐢  hello".into(),
                token_ids: vec![],
            },
        );
        assert_eq!(record.title, "界 🐢 hello");
        let renamed = store.rename(&record.id, "My title", 1, 20).unwrap();
        append_message(
            &mut record,
            MessageRecord {
                id: "m3".into(),
                role: Role::User,
                content: "Another message".into(),
                token_ids: vec![],
            },
        );
        assert_eq!(renamed.title, "My title");
        assert_eq!(record.title, "界 🐢 hello");
    }

    #[test]
    fn restart_quarantines_bad_records_removes_temps_and_marks_active_turn_interrupted() {
        let dir = tempfile::tempdir().unwrap();
        let store = ChatStore::open(dir.path()).unwrap();
        let mut record = create(&store);
        record.turns.push(TurnRecord {
            request_id: "req".into(),
            request_payload: "{}".into(),
            run_id: "run".into(),
            user_message_id: "u".into(),
            assistant_message_id: "a".into(),
            settings: SamplingSettings::default(),
            resolved_seed: "7".into(),
            status: TurnStatus::Running,
            end_reason: None,
            error: None,
            last_stream_sequence: 3,
            ttft_ms: None,
            decode_tokens_per_second: None,
        });
        store.checkpoint(&record).unwrap();
        let id = record.id.clone();
        fs::write(dir.path().join("broken.json"), b"{").unwrap();
        fs::write(dir.path().join(".orphan.tmp"), b"partial").unwrap();
        drop(store);
        let recovered = ChatStore::open(dir.path()).unwrap();
        assert_eq!(
            recovered.get(&id).unwrap().turns[0].status,
            TurnStatus::Interrupted
        );
        assert!(!dir.path().join(".orphan.tmp").exists());
        assert_eq!(
            fs::read_dir(dir.path().join("quarantine")).unwrap().count(),
            1
        );
    }

    #[test]
    fn path_traversal_and_unsupported_schema_are_rejected_or_quarantined() {
        let (dir, store) = open();
        assert!(matches!(store.get("../x"), Err(StoreError::Invalid(_))));
        let mut record = create(&store);
        record.schema_version = 99;
        fs::write(
            dir.path().join(format!("{}.json", record.id)),
            serde_json::to_vec(&record).unwrap(),
        )
        .unwrap();
        assert!(store.list().unwrap().is_empty());
        assert_eq!(
            fs::read_dir(dir.path().join("quarantine")).unwrap().count(),
            1
        );
    }

    #[test]
    fn failed_rename_keeps_previous_destination_and_cleans_temporary_file() {
        let (dir, store) = open();
        let record = create(&store);
        let path = dir.path().join(format!("{}.json", record.id));
        fs::remove_file(&path).unwrap();
        fs::create_dir(&path).unwrap();
        assert!(matches!(store.checkpoint(&record), Err(StoreError::Io(_))));
        assert!(path.is_dir());
        assert!(!fs::read_dir(dir.path()).unwrap().any(|entry| {
            entry
                .unwrap()
                .file_name()
                .to_string_lossy()
                .ends_with(".tmp")
        }));
    }
}
