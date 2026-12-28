#[cfg(windows)]
mod imp {
    use std::{
        fs::{File, OpenOptions},
        io,
        os::windows::{fs::OpenOptionsExt, io::AsRawHandle},
        path::Path,
    };
    use windows_sys::Win32::Storage::FileSystem::{
        GetFileInformationByHandle, BY_HANDLE_FILE_INFORMATION, FILE_FLAG_BACKUP_SEMANTICS,
        FILE_READ_ATTRIBUTES, FILE_SHARE_READ, FILE_SHARE_WRITE,
    };

    #[derive(Clone, Copy, Debug, Eq, PartialEq)]
    pub struct DirectoryIdentity {
        pub volume_serial_number: u32,
        pub file_index: u64,
    }

    pub struct PinnedDirectory {
        _file: File,
        identity: DirectoryIdentity,
    }

    impl PinnedDirectory {
        pub fn identity(&self) -> DirectoryIdentity {
            self.identity
        }
    }

    /// Opens a directory while denying delete/rename sharing, then records its stable file ID.
    /// Keeping the returned value alive pins the pathname until the caller has spawned its child.
    pub fn open_pinned_directory(path: &Path) -> io::Result<PinnedDirectory> {
        let file = OpenOptions::new()
            .access_mode(FILE_READ_ATTRIBUTES)
            .share_mode(FILE_SHARE_READ | FILE_SHARE_WRITE)
            .custom_flags(FILE_FLAG_BACKUP_SEMANTICS)
            .open(path)?;
        if !file.metadata()?.is_dir() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "path is not a directory",
            ));
        }
        let identity = identity_from_file(&file)?;
        Ok(PinnedDirectory {
            _file: file,
            identity,
        })
    }

    fn identity_from_file(file: &File) -> io::Result<DirectoryIdentity> {
        let mut info = BY_HANDLE_FILE_INFORMATION::default();
        // The handle is live and the output pointer refers to initialized writable storage.
        let ok = unsafe { GetFileInformationByHandle(file.as_raw_handle(), &mut info) };
        if ok == 0 {
            return Err(io::Error::last_os_error());
        }
        Ok(DirectoryIdentity {
            volume_serial_number: info.dwVolumeSerialNumber,
            file_index: (u64::from(info.nFileIndexHigh) << 32) | u64::from(info.nFileIndexLow),
        })
    }
}

#[cfg(windows)]
pub use imp::{open_pinned_directory, DirectoryIdentity, PinnedDirectory};
