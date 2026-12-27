package com.synthexis.keimkernstudio;

import android.app.NativeActivity;
import android.content.ActivityNotFoundException;
import android.content.Intent;
import android.database.Cursor;
import android.net.Uri;
import android.os.Bundle;
import android.util.Base64;
import android.provider.DocumentsContract;
import android.provider.OpenableColumns;
import android.content.ContentResolver;

import org.json.JSONArray;
import org.json.JSONObject;

import java.io.File;
import java.io.FileOutputStream;
import java.io.IOException;
import java.io.InputStream;
import java.io.OutputStream;
import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.HashSet;
import java.util.List;
import java.util.Map;
import java.util.HashMap;
import java.util.Set;

/** SAF bridge for the Rust/eframe NativeActivity. Selected provider documents are
 * copied into app-private storage because the current Rust data pipeline consumes
 * ordinary filesystem paths rather than content:// URIs. */
public final class SafActivity extends NativeActivity {
    private static final int MODE_FILE = 0;
    private static final int MODE_FILES = 1;
    private static final int MODE_TREE = 2;
    private static final int MODE_SAVE = 3;
    private static final int MODE_CREATE_TREE = 4;
    private static final long MAX_FILE_BYTES = 512L * 1024L * 1024L;
    private static final long MAX_TREE_BYTES = 1024L * 1024L * 1024L;
    private static final int MAX_TREE_FILES = 2500;
    private static final int MAX_TREE_DEPTH = 24;
    private static final int BUFFER_BYTES = 64 * 1024;
    private static final long MAX_GLB_BYTES = 12L * 1024L * 1024L;
    private static final int MAX_GLB_BASE64_CHARS = (int) (((MAX_GLB_BYTES + 2L) / 3L) * 4L);
    private static final int MAX_SPARK_PAYLOAD_BYTES = 128 * 1024;
    private static final String GLB_BASE64_PREFIX = "KEIMKERN_GLTF_BASE64\n";

    private final Map<Integer, PendingRequest> pendingRequests = new HashMap<>();

    private static native void onSafResult(int requestId, String pathsJson, String error);

    /** Called from Rust. All picker launches are posted to Android's UI thread. */
    public void requestSafSelection(
            int requestId,
            int mode,
            String mimeTypes,
            boolean allowMultiple,
            String title,
            String suggestedName,
            String destinationDirectory,
            String savePayload,
            String backupPath) {
        final PendingRequest request = new PendingRequest(
                mode,
                mimeTypes == null ? "*/*" : mimeTypes,
                allowMultiple,
                title == null ? "Select a document" : title,
                suggestedName == null ? "document.jsonl" : suggestedName,
                destinationDirectory == null ? "" : destinationDirectory,
                savePayload == null ? "" : savePayload,
                backupPath == null ? "" : backupPath);
        runOnUiThread(() -> {
            Intent intent;
            if (mode == MODE_TREE || mode == MODE_CREATE_TREE) {
                intent = new Intent(Intent.ACTION_OPEN_DOCUMENT_TREE);
            } else if (mode == MODE_SAVE) {
                intent = new Intent(Intent.ACTION_CREATE_DOCUMENT);
                intent.addCategory(Intent.CATEGORY_OPENABLE);
                intent.setType(request.mimeTypes);
                intent.putExtra(Intent.EXTRA_TITLE, request.suggestedName);
            } else {
                intent = new Intent(Intent.ACTION_OPEN_DOCUMENT);
                intent.addCategory(Intent.CATEGORY_OPENABLE);
                String[] choices = request.mimeTypes.split(",");
                intent.setType(choices.length == 0 ? "*/*" : choices[0].trim());
                if (choices.length > 1 || "*/*".equals(intent.getType())) {
                    intent.putExtra(Intent.EXTRA_MIME_TYPES, choices);
                }
                if (mode == MODE_FILES && allowMultiple) {
                    intent.putExtra(Intent.EXTRA_ALLOW_MULTIPLE, true);
                }
            }
            int grantFlags = Intent.FLAG_GRANT_READ_URI_PERMISSION;
            if (mode == MODE_SAVE || mode == MODE_CREATE_TREE) {
                grantFlags |= Intent.FLAG_GRANT_WRITE_URI_PERMISSION;
            }
            intent.addFlags(grantFlags | Intent.FLAG_GRANT_PERSISTABLE_URI_PERMISSION);
            try {
                pendingRequests.put(requestId, request);
                startActivityForResult(intent, requestId);
            } catch (ActivityNotFoundException | SecurityException error) {
                pendingRequests.remove(requestId);
                deliver(requestId, new ArrayList<>(), "Android document picker could not open: " + error.getMessage());
            }
        });
    }

    @Override
    protected void onActivityResult(int requestCode, int resultCode, Intent data) {
        super.onActivityResult(requestCode, resultCode, data);
        PendingRequest request = pendingRequests.remove(requestCode);
        if (request == null) {
            return;
        }
        if (resultCode != RESULT_OK || data == null) {
            deliver(requestCode, new ArrayList<>(), "");
            return;
        }
        try {
            ArrayList<String> paths;
            if (request.mode == MODE_SAVE) {
                Uri uri = data.getData();
                if (uri == null) {
                    throw new IOException("The document provider returned no destination URI.");
                }
                paths = new ArrayList<>();
                paths.add(saveDocument(uri, request, requestCode));
            } else if (request.mode == MODE_CREATE_TREE) {
                Uri treeUri = data.getData();
                if (treeUri == null) {
                    throw new IOException("The document provider returned no destination folder.");
                }
                paths = new ArrayList<>();
                paths.add(createSparkProject(treeUri, request.savePayload));
            } else if (request.mode == MODE_TREE) {
                Uri treeUri = data.getData();
                if (treeUri == null) {
                    throw new IOException("The document provider returned no folder URI.");
                }
                paths = new ArrayList<>();
                paths.add(copyTree(treeUri, requestCode, request.destinationDirectory));
            } else {
                paths = copyPickedDocuments(data, requestCode, request);
            }
            deliver(requestCode, paths, "");
        } catch (Exception error) {
            deliver(requestCode, new ArrayList<>(), error.getMessage() == null ? error.toString() : error.getMessage());
        }
    }

    private ArrayList<String> copyPickedDocuments(Intent data, int requestId, PendingRequest request) throws IOException {
        List<Uri> uris = new ArrayList<>();
        if (request.mode == MODE_FILES && data.getClipData() != null) {
            for (int index = 0; index < data.getClipData().getItemCount(); index++) {
                Uri uri = data.getClipData().getItemAt(index).getUri();
                if (uri != null) uris.add(uri);
            }
        }
        if (uris.isEmpty() && data.getData() != null) {
            uris.add(data.getData());
        }
        if (uris.isEmpty()) {
            throw new IOException("No document was returned by the Android picker.");
        }
        File destination = requestDirectory(requestId, request.destinationDirectory);
        ArrayList<String> copied = new ArrayList<>();
        long total = 0;
        for (Uri uri : uris) {
            if (copied.size() >= 64) {
                throw new IOException("At most 64 documents can be selected at once.");
            }
            CopyResult result = copyUri(uri, destination, MAX_FILE_BYTES, MAX_TREE_BYTES - total);
            total += result.bytes;
            copied.add(result.file.getCanonicalPath());
        }
        return copied;
    }

    private String createSparkProject(Uri treeUri, String payloadText) throws IOException {
        if (payloadText == null || payloadText.getBytes(StandardCharsets.UTF_8).length > MAX_SPARK_PAYLOAD_BYTES) {
            throw new IOException("The Spark starter project exceeds the 128 KiB export limit.");
        }
        final JSONObject payload;
        try {
            payload = new JSONObject(payloadText);
        } catch (Exception error) {
            throw new IOException("The Spark starter project payload is not valid JSON.", error);
        }
        String folderName = payload.optString("folder_name", "").trim();
        if (!safeProjectFolderName(folderName)) {
            throw new IOException("The Spark project folder name is invalid.");
        }
        ArrayList<Uri> created = new ArrayList<>();
        try {
            String rootId = DocumentsContract.getTreeDocumentId(treeUri);
            Uri root = DocumentsContract.buildDocumentUriUsingTree(treeUri, rootId);
            Uri project = createSafDirectory(root, folderName, created);
            Map<String, Uri> directories = new HashMap<>();
            directories.put("", project);
            JSONArray directoryNames = payload.getJSONArray("directories");
            if (directoryNames.length() > 3) throw new IOException("The Spark starter lists too many folders.");
            for (int index = 0; index < directoryNames.length(); index++) {
                String name = directoryNames.getString(index);
                if (!("scripts".equals(name) || "mods".equals(name) || "addons".equals(name)) || directories.containsKey(name)) {
                    throw new IOException("The Spark starter contains an unsupported folder name.");
                }
                directories.put(name, createSafDirectory(project, name, created));
            }
            JSONArray files = payload.getJSONArray("files");
            if (files.length() == 0 || files.length() > 8) throw new IOException("The Spark starter file list is invalid.");
            Set<String> written = new HashSet<>();
            for (int index = 0; index < files.length(); index++) {
                JSONObject file = files.getJSONObject(index);
                String relative = file.getString("path");
                String content = file.getString("content");
                if (!isSparkStarterFile(relative) || !written.add(relative)
                        || content.getBytes(StandardCharsets.UTF_8).length > 64 * 1024) {
                    throw new IOException("The Spark starter contains an unsupported or oversized file.");
                }
                String parentName = "";
                String fileName = relative;
                int slash = relative.indexOf('/');
                if (slash >= 0) {
                    if (relative.indexOf('/', slash + 1) >= 0) throw new IOException("The Spark starter file path is invalid.");
                    parentName = relative.substring(0, slash);
                    fileName = relative.substring(slash + 1);
                }
                Uri parent = directories.get(parentName);
                if (parent == null) throw new IOException("The Spark starter is missing a required folder.");
                if ("project.json".equals(relative)) {
                    try {
                        if (!"stanbeyond-1".equals(new JSONObject(content).optString("format"))) {
                            throw new IOException("The Spark starter manifest has an unsupported format.");
                        }
                    } catch (Exception error) {
                        if (error instanceof IOException) throw (IOException) error;
                        throw new IOException("The Spark starter manifest is invalid.", error);
                    }
                }
                Uri document = DocumentsContract.createDocument(
                        getContentResolver(), parent,
                        relative.endsWith(".json") ? "application/json" : "text/plain",
                        fileName);
                if (document == null) throw new IOException("The document provider could not create a Spark project file.");
                created.add(document);
                try (OutputStream output = getContentResolver().openOutputStream(document, "w")) {
                    if (output == null) throw new IOException("Could not open a Spark project file for writing.");
                    output.write(content.getBytes(StandardCharsets.UTF_8));
                    output.flush();
                }
            }
            if (!written.contains("project.json")) throw new IOException("The Spark starter is missing project.json.");
            return project.toString();
        } catch (Exception error) {
            for (int index = created.size() - 1; index >= 0; index--) {
                try { DocumentsContract.deleteDocument(getContentResolver(), created.get(index)); } catch (Exception ignored) { }
            }
            if (error instanceof IOException) throw (IOException) error;
            throw new IOException("Could not create the Spark starter in the selected folder: " + error.getMessage(), error);
        }
    }

    private Uri createSafDirectory(Uri parent, String name, List<Uri> created) throws IOException {
        Uri directory = DocumentsContract.createDocument(
                getContentResolver(), parent, DocumentsContract.Document.MIME_TYPE_DIR, name);
        if (directory == null) throw new IOException("The document provider could not create the Spark project folder.");
        created.add(directory);
        return directory;
    }

    private static boolean safeProjectFolderName(String name) {
        return !name.isEmpty() && name.length() <= 80 && !name.startsWith(".")
                && !name.equals("..") && !name.contains("/") && !name.contains("\\")
                && !name.matches(".*[\\p{Cntrl}].*");
    }

    private static boolean isSparkStarterFile(String path) {
        return "project.json".equals(path) || "README-keimkern-spark.md".equals(path)
                || "scripts/main.lua".equals(path) || "scripts/main.basic".equals(path);
    }

    private String copyTree(Uri treeUri, int requestId, String requestedDestination) throws IOException {
        File destination = requestDirectory(requestId, requestedDestination);
        File root = new File(destination, "selected-folder");
        if (!root.mkdirs() && !root.isDirectory()) {
            throw new IOException("Could not create a private folder for the selected documents.");
        }
        String treeDocumentId = DocumentsContract.getTreeDocumentId(treeUri);
        CopyBudget budget = new CopyBudget();
        Set<String> visited = new HashSet<>();
        copyChildren(treeUri, treeDocumentId, root, 0, visited, budget);
        return root.getCanonicalPath();
    }

    private void copyChildren(
            Uri treeUri,
            String parentDocumentId,
            File destination,
            int depth,
            Set<String> visited,
            CopyBudget budget) throws IOException {
        if (depth > MAX_TREE_DEPTH) {
            throw new IOException("The selected folder exceeds the safe nesting-depth limit.");
        }
        Uri childrenUri = DocumentsContract.buildChildDocumentsUriUsingTree(treeUri, parentDocumentId);
        String[] projection = {
                DocumentsContract.Document.COLUMN_DOCUMENT_ID,
                DocumentsContract.Document.COLUMN_DISPLAY_NAME,
                DocumentsContract.Document.COLUMN_MIME_TYPE
        };
        ContentResolver resolver = getContentResolver();
        try (Cursor cursor = resolver.query(childrenUri, projection, null, null, null)) {
            if (cursor == null) {
                throw new IOException("The document provider could not list the selected folder.");
            }
            int idColumn = cursor.getColumnIndexOrThrow(DocumentsContract.Document.COLUMN_DOCUMENT_ID);
            int nameColumn = cursor.getColumnIndexOrThrow(DocumentsContract.Document.COLUMN_DISPLAY_NAME);
            int mimeColumn = cursor.getColumnIndexOrThrow(DocumentsContract.Document.COLUMN_MIME_TYPE);
            while (cursor.moveToNext()) {
                if (++budget.files > MAX_TREE_FILES) {
                    throw new IOException("The selected folder contains more than 2,500 items.");
                }
                String documentId = cursor.getString(idColumn);
                if (documentId == null || !visited.add(documentId)) {
                    continue;
                }
                String name = safeName(cursor.getString(nameColumn));
                String mime = cursor.getString(mimeColumn);
                File target = new File(destination, name);
                Uri documentUri = DocumentsContract.buildDocumentUriUsingTree(treeUri, documentId);
                if (DocumentsContract.Document.MIME_TYPE_DIR.equals(mime)) {
                    if (!target.mkdirs() && !target.isDirectory()) {
                        target = uniqueFile(destination, name);
                        if (!target.mkdirs() && !target.isDirectory()) {
                            throw new IOException("Could not create an imported folder.");
                        }
                    }
                    copyChildren(treeUri, documentId, target, depth + 1, visited, budget);
                } else {
                    CopyResult result = copyUri(documentUri, destination, MAX_FILE_BYTES, MAX_TREE_BYTES - budget.bytes);
                    budget.bytes += result.bytes;
                }
            }
        }
    }

    private CopyResult copyUri(Uri uri, File directory, long fileLimit, long totalRemaining) throws IOException {
        if (totalRemaining <= 0) {
            throw new IOException("The selected documents exceed the 1 GiB import limit.");
        }
        String displayName = queryDisplayName(uri);
        File output = uniqueFile(directory, safeName(displayName));
        long copied = 0;
        byte[] buffer = new byte[BUFFER_BYTES];
        try (InputStream input = getContentResolver().openInputStream(uri)) {
            if (input == null) {
                throw new IOException("Could not open a selected document from its provider.");
            }
            try (FileOutputStream fileOutput = new FileOutputStream(output)) {
                int read;
                while ((read = input.read(buffer)) != -1) {
                    copied += read;
                    if (copied > fileLimit || copied > totalRemaining) {
                        throw new IOException("A selected document exceeds the safe import-size limit.");
                    }
                    fileOutput.write(buffer, 0, read);
                }
                fileOutput.getFD().sync();
            }
        } catch (Exception error) {
            // A failed or oversized import must not leave a partial document behind.
            //noinspection ResultOfMethodCallIgnored
            output.delete();
            if (error instanceof IOException) throw (IOException) error;
            throw new IOException("Could not copy a selected document: " + error.getMessage(), error);
        }
        return new CopyResult(output, copied);
    }

    private String saveDocument(Uri uri, PendingRequest request, int requestId) throws IOException {
        byte[] bytes;
        if (request.savePayload.startsWith(GLB_BASE64_PREFIX)) {
            String encoded = request.savePayload.substring(GLB_BASE64_PREFIX.length());
            if (encoded.isEmpty() || encoded.length() > MAX_GLB_BASE64_CHARS
                    || (encoded.length() & 3) != 0
                    || !encoded.matches("[A-Za-z0-9+/]*={0,2}")) {
                throw new IOException("The GLB export has invalid or oversized Base64 data.");
            }
            try {
                bytes = Base64.decode(encoded, Base64.NO_WRAP);
            } catch (IllegalArgumentException error) {
                throw new IOException("The GLB export could not be decoded.", error);
            }
            if (bytes.length < 12 || bytes.length > MAX_GLB_BYTES
                    || bytes[0] != 'g' || bytes[1] != 'l' || bytes[2] != 'T' || bytes[3] != 'F'
                    || (bytes[4] & 0xff) != 2 || bytes[5] != 0 || bytes[6] != 0 || bytes[7] != 0) {
                throw new IOException("The export is not a valid, bounded glTF binary (GLB 2.0) file.");
            }
            long declaredLength = (bytes[8] & 0xffL) | ((bytes[9] & 0xffL) << 8)
                    | ((bytes[10] & 0xffL) << 16) | ((bytes[11] & 0xffL) << 24);
            if (declaredLength != bytes.length) {
                throw new IOException("The GLB header length does not match the exported data.");
            }
        } else {
            bytes = request.savePayload.getBytes(StandardCharsets.UTF_8);
            if (bytes.length > 1024 * 1024) {
                throw new IOException("Text exports exceed the 1 MiB safety limit.");
            }
        }
        try (OutputStream output = getContentResolver().openOutputStream(uri, "w")) {
            if (output == null) throw new IOException("Could not open the selected export document.");
            output.write(bytes);
            output.flush();
        }
        File backup = request.backupPath.trim().isEmpty()
                ? new File(requestDirectory(requestId, request.destinationDirectory), request.suggestedName)
                : new File(request.backupPath);
        File filesRoot = getFilesDir().getCanonicalFile();
        String backupPath = backup.getCanonicalPath();
        if (!backupPath.startsWith(filesRoot.getPath() + File.separator)) {
            throw new IOException("The local manifest backup must remain inside app-private storage.");
        }
        File parent = backup.getParentFile();
        if (parent == null || (!parent.mkdirs() && !parent.isDirectory())) {
            throw new IOException("Could not create the local manifest backup folder.");
        }
        try (FileOutputStream local = new FileOutputStream(backup)) {
            local.write(bytes);
            local.getFD().sync();
        }
        return backup.getCanonicalPath();
    }

    private File requestDirectory(int requestId, String requestedDestination) throws IOException {
        File filesRoot = getFilesDir().getCanonicalFile();
        File destination;
        if (requestedDestination == null || requestedDestination.trim().isEmpty()) {
            destination = new File(new File(filesRoot, "selected_documents"), Integer.toString(requestId));
        } else {
            destination = new File(requestedDestination);
        }
        if (!destination.mkdirs() && !destination.isDirectory()) {
            throw new IOException("Could not create the app-private import folder.");
        }
        String canonical = destination.getCanonicalPath();
        if (!canonical.equals(filesRoot.getPath()) && !canonical.startsWith(filesRoot.getPath() + File.separator)) {
            throw new IOException("Imports are restricted to app-private storage.");
        }
        return destination.getCanonicalFile();
    }

    private String queryDisplayName(Uri uri) {
        String name = null;
        try (Cursor cursor = getContentResolver().query(uri, new String[]{OpenableColumns.DISPLAY_NAME}, null, null, null)) {
            if (cursor != null && cursor.moveToFirst()) {
                int column = cursor.getColumnIndex(OpenableColumns.DISPLAY_NAME);
                if (column >= 0) name = cursor.getString(column);
            }
        } catch (Exception ignored) {
            // Some providers do not expose OpenableColumns; use a safe fallback.
        }
        if (name == null || name.trim().isEmpty()) name = "document";
        return name;
    }

    private static String safeName(String input) {
        String name = input == null ? "document" : input.trim();
        name = name.replaceAll("[\\\\/:*?\"<>|\\p{Cntrl}]", "_");
        while (name.startsWith(".")) name = name.substring(1);
        if (name.isEmpty()) name = "document";
        if (name.length() > 180) name = name.substring(0, 180);
        return name;
    }

    private static File uniqueFile(File parent, String name) throws IOException {
        File candidate = new File(parent, name);
        if (!candidate.exists()) return candidate;
        int dot = name.lastIndexOf('.');
        String base = dot > 0 ? name.substring(0, dot) : name;
        String extension = dot > 0 ? name.substring(dot) : "";
        for (int suffix = 2; suffix < 10000; suffix++) {
            candidate = new File(parent, base + " (" + suffix + ")" + extension);
            if (!candidate.exists()) return candidate;
        }
        throw new IOException("Could not make a unique name for an imported document.");
    }

    private static void deliver(int requestId, ArrayList<String> paths, String error) {
        try {
            onSafResult(requestId, new JSONArray(paths).toString(), error == null ? "" : error);
        } catch (UnsatisfiedLinkError ignored) {
            // The app is already being torn down; there is no live Rust receiver.
        }
    }

    private static final class PendingRequest {
        final int mode;
        final String mimeTypes;
        final boolean allowMultiple;
        final String title;
        final String suggestedName;
        final String destinationDirectory;
        final String savePayload;
        final String backupPath;

        PendingRequest(int mode, String mimeTypes, boolean allowMultiple, String title,
                       String suggestedName, String destinationDirectory, String savePayload,
                       String backupPath) {
            this.mode = mode;
            this.mimeTypes = mimeTypes;
            this.allowMultiple = allowMultiple;
            this.title = title;
            this.suggestedName = suggestedName;
            this.destinationDirectory = destinationDirectory;
            this.savePayload = savePayload;
            this.backupPath = backupPath;
        }
    }

    private static final class CopyBudget {
        int files;
        long bytes;
    }

    private static final class CopyResult {
        final File file;
        final long bytes;
        CopyResult(File file, long bytes) {
            this.file = file;
            this.bytes = bytes;
        }
    }
}
