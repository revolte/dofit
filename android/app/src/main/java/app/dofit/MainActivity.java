package app.dofit;

import android.app.Activity;
import android.app.AlertDialog;
import android.content.DialogInterface;
import android.content.Intent;
import android.database.Cursor;
import android.net.Uri;
import android.os.Bundle;
import android.os.Handler;
import android.os.Looper;
import android.os.StatFs;
import android.provider.OpenableColumns;
import android.view.View;
import android.view.WindowManager;
import android.view.inputmethod.EditorInfo;
import android.widget.EditText;
import android.widget.LinearLayout;
import android.widget.ProgressBar;
import android.widget.ScrollView;
import android.widget.TextView;
import android.widget.Toast;

import java.io.File;
import java.io.FileInputStream;
import java.io.IOException;
import java.io.InputStream;
import java.util.List;
import java.util.Locale;

/** The first screen: what this phone can run, the models that fit, downloads, and finding
 *  more models on Hugging Face. */
public class MainActivity extends Activity {
    private static final int PICK_FILE = 1;

    private Store store;
    private final Handler ui = new Handler(Looper.getMainLooper());
    private LinearLayout phoneBox, modelsBox, hubBox;
    private EditText search;
    private boolean renderQueued;

    static final String AUTHOR = "revolte";

    /** The app's version, from the manifest ("0.1.4"). */
    String version() {
        try {
            return getPackageManager().getPackageInfo(getPackageName(), 0).versionName;
        } catch (android.content.pm.PackageManager.NameNotFoundException e) {
            return "?";
        }
    }

    @Override
    protected void onCreate(Bundle saved) {
        super.onCreate(saved);
        store = Store.get(this);
        getWindow().getDecorView().setBackgroundColor(Ui.BG);
        if (getActionBar() != null) {
            getActionBar().setSubtitle("version " + version() + " · by " + AUTHOR);
        }

        ScrollView scroll = new ScrollView(this);
        LinearLayout root = Ui.column(this);
        int p = Ui.dp(this, 16);
        root.setPadding(p, p, p, p);
        scroll.addView(root);

        phoneBox = Ui.column(this);
        root.addView(phoneBox);

        root.addView(Ui.title(this, "Models for this phone"));
        modelsBox = Ui.column(this);
        root.addView(modelsBox);

        root.addView(Ui.title(this, "More models"));
        LinearLayout more = Ui.card(this);
        more.addView(Ui.text(this, "Search Hugging Face for GGUF models, for example \"qwen\", \"phi\" or \"smollm\".",
                14, Ui.DIM, false));
        LinearLayout searchRow = Ui.row(this);
        search = new EditText(this);
        search.setHint("Search");
        search.setSingleLine(true);
        search.setTextColor(Ui.TEXT);
        search.setHintTextColor(Ui.DIM);
        search.setImeOptions(EditorInfo.IME_ACTION_SEARCH);
        search.setOnEditorActionListener(new TextView.OnEditorActionListener() {
            public boolean onEditorAction(TextView v, int actionId, android.view.KeyEvent e) {
                runSearch();
                return true;
            }
        });
        searchRow.addView(search, new LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1));
        searchRow.addView(Ui.button(this, "Search", true, new View.OnClickListener() {
            public void onClick(View v) {
                runSearch();
            }
        }));
        more.addView(searchRow);
        hubBox = Ui.column(this);
        more.addView(hubBox);
        more.addView(Ui.button(this, "Open a GGUF file on this phone", false, new View.OnClickListener() {
            public void onClick(View v) {
                Intent i = new Intent(Intent.ACTION_OPEN_DOCUMENT);
                i.addCategory(Intent.CATEGORY_OPENABLE);
                i.setType("*/*");
                startActivityForResult(i, PICK_FILE);
            }
        }));
        root.addView(more);

        TextView foot = Ui.text(this, "Models run on this phone with llama.cpp. Your chats stay on the phone; "
                + "the internet is only used to download models.\n\nDofit for Android " + version()
                + " · made by " + AUTHOR + " · github.com/revolte/dofit", 12, Ui.DIM, false);
        foot.setPadding(0, Ui.dp(this, 8), 0, Ui.dp(this, 8));
        root.addView(foot);
        root.addView(Ui.button(this, "Open-source licenses", false, new View.OnClickListener() {
            public void onClick(View v) {
                showLicenses();
            }
        }));
        View gap = new View(this);
        root.addView(gap, new LinearLayout.LayoutParams(1, Ui.dp(this, 24)));

        setContentView(scroll);
    }

    @Override
    protected void onResume() {
        super.onResume();
        store.refreshPhone();
        render();
    }

    // ---- phone and models ------------------------------------------------------------------

    private void render() {
        renderQueued = false;
        renderPhone();
        renderModels();
        boolean active = false;
        synchronized (store.jobs) {
            for (Store.Job j : store.jobs.values()) {
                active |= !j.finished;
            }
        }
        if (active) {
            getWindow().addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON);
        } else {
            getWindow().clearFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON);
        }
    }

    /** Re-draw soon (at most a few times a second while downloads report progress). */
    private void renderSoon() {
        if (renderQueued) {
            return;
        }
        renderQueued = true;
        ui.postDelayed(new Runnable() {
            public void run() {
                if (!isFinishing()) {
                    render();
                }
            }
        }, 300);
    }

    private void renderPhone() {
        PhoneSpec ph = store.phone;
        phoneBox.removeAllViews();
        LinearLayout c = Ui.card(this);
        c.addView(Ui.text(this, ph.device, 20, Ui.TEXT, true));
        String chip = ph.chip.isEmpty() ? "" : ph.chip + " · ";
        c.addView(Ui.text(this, chip + "Android " + ph.android, 14, Ui.DIM, false));
        String cores = ph.littleCores > 0
                ? String.format(Locale.US, "%d fast cores + %d small cores (Dofit uses the %d fast ones)",
                ph.bigCores, ph.littleCores, ph.threads())
                : String.format(Locale.US, "%d cores (Dofit uses %d)", ph.bigCores, ph.threads());
        String engine = ph.engineVariants().get(0);
        String speedBuild = engine.equals("v86") ? "newest (i8mm)" : engine.equals("v82") ? "fast (dot product)" : "basic";
        String body = String.format(Locale.US,
                "%s RAM, %s free right now.\nDofit plans for up to %s for a model, leaving %s for Android and your other apps.\n%s\nEngine build: %s",
                Planner.gb(ph.ramTotal), Planner.gb(ph.ramFreeNow), Planner.gb(ph.modelBudget()),
                Planner.gb(ph.reserve()), cores, speedBuild);
        TextView t = Ui.text(this, body, 14, Ui.TEXT, false);
        t.setPadding(0, Ui.dp(this, 8), 0, 0);
        c.addView(t);
        if (store.measuredBandwidth() > 0) {
            c.addView(Ui.text(this, String.format(Locale.US, "Speeds below use what your chats measured (%.1f GB/s).",
                    store.measuredBandwidth() / 1e9), 12, Ui.DIM, false));
        }
        phoneBox.addView(c);
    }

    private void openPage(String url) {
        try {
            startActivity(new Intent(Intent.ACTION_VIEW, Uri.parse(url)));
        } catch (RuntimeException e) {   // no browser
            Toast.makeText(this, url, Toast.LENGTH_LONG).show();
        }
    }

    private void showLicenses() {
        ScrollView sv = new ScrollView(this);
        TextView t = Ui.text(this, Licenses.TEXT, 12, Ui.TEXT, false);
        int p = Ui.dp(this, 20);
        t.setPadding(p, p, p, p);
        t.setTextIsSelectable(true);
        sv.addView(t);
        new AlertDialog.Builder(this).setTitle("Open-source licenses").setView(sv)
                .setPositiveButton("Close", null).show();
    }

    private void renderModels() {
        modelsBox.removeAllViews();
        for (final Hub.Model m : store.models()) {
            modelsBox.addView(modelCard(m));
        }
    }

    private View modelCard(final Hub.Model m) {
        LinearLayout c = Ui.card(this);
        Planner.Plan plan = store.plan(m);
        LinearLayout head = Ui.row(this);
        TextView name = Ui.text(this, m.title, 16, Ui.TEXT, true);
        head.addView(name, new LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1));
        head.addView(Ui.badge(this, plan.fitLabel(), Ui.fitColor(plan.fit)));
        c.addView(head);
        if (!m.blurb.isEmpty()) {
            c.addView(Ui.text(this, m.blurb, 14, Ui.DIM, false));
        }
        String src = m.repo.isEmpty() ? "imported file" : m.repo;
        String facts = String.format(Locale.US, "%s download · needs about %s while chatting (%d tokens of memory)",
                Planner.gb(m.size), Planner.gb(plan.need), plan.ctx);
        c.addView(Ui.text(this, facts, 13, Ui.TEXT, false));
        if (!plan.speedLabel().isEmpty()) {
            c.addView(Ui.text(this, plan.speedLabel(), 13, Ui.TEXT, false));
        }
        if (!plan.note.isEmpty()) {
            c.addView(Ui.text(this, plan.note, 13, Ui.TIGHT, false));
        }
        c.addView(Ui.text(this, src, 12, Ui.DIM, false));
        String lic = Hub.licenseLabel(m);
        if (!lic.isEmpty()) {
            boolean open = Hub.openLicense(m.license);
            TextView lt = Ui.text(this, lic, 12, open ? Ui.DIM : Ui.TIGHT, false);
            if (!m.licenseUrl.isEmpty()) {
                lt.setOnClickListener(new View.OnClickListener() {
                    public void onClick(View v) {
                        openPage(m.licenseUrl);
                    }
                });
            }
            c.addView(lt);
        }

        if (!m.cannotChat.isEmpty()) {
            c.addView(Ui.text(this, m.cannotChat, 13, Ui.NO, false));
        }

        Store.Job job;
        synchronized (store.jobs) {
            job = store.jobs.get(m.key());
        }
        LinearLayout buttons = Ui.row(this);
        if (job != null && !job.finished) {
            ProgressBar bar = new ProgressBar(this, null, android.R.attr.progressBarStyleHorizontal);
            bar.setMax(1000);
            bar.setProgress(job.total > 0 ? (int) (1000 * job.done / job.total) : 0);
            c.addView(bar);
            String pct = job.total > 0 ? String.format(Locale.US, "%.0f%% of %s", 100.0 * job.done / job.total,
                    Planner.gb(job.total)) : Planner.gb(job.done);
            c.addView(Ui.text(this, "Downloading: " + pct + ". Keep Dofit open until it finishes.", 13, Ui.DIM, false));
            final Store.Job j = job;
            buttons.addView(Ui.button(this, "Cancel", false, new View.OnClickListener() {
                public void onClick(View v) {
                    j.cancel.set(true);
                }
            }));
        } else if (store.isDownloaded(m)) {
            if (m.cannotChat.isEmpty()) {
                buttons.addView(Ui.button(this, "Chat", true, new View.OnClickListener() {
                    public void onClick(View v) {
                        Intent i = new Intent(MainActivity.this, ChatActivity.class);
                        i.putExtra("model", m.key());
                        startActivity(i);
                    }
                }));
            }
            buttons.addView(Ui.button(this, "Delete", false, new View.OnClickListener() {
                public void onClick(View v) {
                    confirmDelete(m);
                }
            }));
        } else {
            if (job != null && job.error != null) {
                c.addView(Ui.text(this, job.error, 13, Ui.NO, false));
            }
            boolean resumable = new File(store.fileFor(m).getPath() + ".part").exists();
            if (m.cannotChat.isEmpty()) {
                buttons.addView(Ui.button(this, resumable ? "Continue download" : "Download", plan.fit != Planner.Fit.NO,
                        new View.OnClickListener() {
                            public void onClick(View v) {
                                startDownload(m);
                            }
                        }));
            }
            if (!m.repo.isEmpty() && !isSuggested(m)) {
                buttons.addView(Ui.button(this, "Remove", false, new View.OnClickListener() {
                    public void onClick(View v) {
                        new File(store.fileFor(m).getPath() + ".part").delete();
                        store.removeCustom(m);
                        render();
                    }
                }));
            }
        }
        c.addView(buttons);
        return c;
    }

    private static boolean isSuggested(Hub.Model m) {
        for (Hub.Model s : Hub.suggested()) {
            if (s.key().equals(m.key())) {
                return true;
            }
        }
        return false;
    }

    private void confirmDelete(final Hub.Model m) {
        new AlertDialog.Builder(this)
                .setTitle("Delete " + m.title + "?")
                .setMessage("This frees " + Planner.gb(m.size) + ". You can download it again later.")
                .setPositiveButton("Delete", new DialogInterface.OnClickListener() {
                    public void onClick(DialogInterface d, int w) {
                        store.fileFor(m).delete();
                        if (m.repo.isEmpty()) {
                            store.removeCustom(m);
                        }
                        render();
                    }
                })
                .setNegativeButton("Keep", null)
                .show();
    }

    // ---- downloads ----------------------------------------------------------------------

    private void startDownload(final Hub.Model m) {
        synchronized (store.jobs) {
            for (Store.Job j : store.jobs.values()) {
                if (!j.finished) {
                    toast("One download at a time: wait for the current one or cancel it.");
                    return;
                }
            }
        }
        final File dest = store.fileFor(m);
        File part = new File(dest.getPath() + ".part");
        long need = m.size - (part.exists() ? part.length() : 0) + 200L * 1024 * 1024;
        long free = new StatFs(dest.getParent()).getAvailableBytes();
        if (free < need) {
            toast("Not enough storage: this needs " + Planner.gb(need) + " free, the phone has " + Planner.gb(free) + ".");
            return;
        }
        final Store.Job job = new Store.Job();
        job.total = m.size;
        synchronized (store.jobs) {
            store.jobs.put(m.key(), job);
        }
        render();
        new Thread(new Runnable() {
            public void run() {
                try {
                    Hub.download(m.url(), dest, m.size, job.cancel, new Hub.Progress() {
                        public void update(long done, long total) {
                            job.done = done;
                            job.total = total;
                            ui.post(new Runnable() {
                                public void run() {
                                    renderSoon();
                                }
                            });
                        }
                    });
                    fillMetadata(m, dest);
                } catch (IOException e) {
                    job.error = job.cancel.get() ? "Download paused. Tap Continue download to resume it."
                            : "Download failed: " + e.getMessage();
                }
                job.finished = true;
                ui.post(new Runnable() {
                    public void run() {
                        if (!isFinishing()) {
                            render();
                        }
                    }
                });
            }
        }, "download").start();
    }

    /** After a download or import: read the file's own metadata for exact planning. */
    private void fillMetadata(Hub.Model m, File f) {
        try {
            FileInputStream in = new FileInputStream(f);
            try {
                Gguf g = Gguf.read(in);
                if (g.kvBytesPerToken() > 0) {
                    m.kvPerToken = g.kvBytesPerToken();
                }
                m.tableBytes = g.tableBytes(f.length());
                m.cannotChat = g.cannotChat();
                if (g.ctxTrain > 0) {
                    m.ctxTrain = g.ctxTrain;
                }
                m.size = f.length();
                if (g.name.toLowerCase(Locale.US).startsWith("qwen3") && !g.name.toLowerCase(Locale.US).contains("2507")
                        && !g.name.toLowerCase(Locale.US).contains("instruct")) {
                    m.hybridThinking = true;
                }
            } finally {
                in.close();
            }
        } catch (IOException ignored) {
            // keep the estimates
        }
        if (!isSuggested(m)) {
            store.addCustom(m);
        }
    }

    // ---- Hugging Face search --------------------------------------------------------------

    private void runSearch() {
        final String q = search.getText().toString().trim();
        if (q.isEmpty()) {
            return;
        }
        hubBox.removeAllViews();
        hubBox.addView(Ui.text(this, "Searching…", 14, Ui.DIM, false));
        new Thread(new Runnable() {
            public void run() {
                try {
                    final List<String> repos = Hub.search(q);
                    ui.post(new Runnable() {
                        public void run() {
                            showRepos(repos);
                        }
                    });
                } catch (final Exception e) {
                    hubMessage("Search failed: " + e.getMessage());
                }
            }
        }, "search").start();
    }

    private void hubMessage(final String s) {
        ui.post(new Runnable() {
            public void run() {
                hubBox.removeAllViews();
                hubBox.addView(Ui.text(MainActivity.this, s, 14, Ui.NO, false));
            }
        });
    }

    private void showRepos(List<String> repos) {
        hubBox.removeAllViews();
        if (repos.isEmpty()) {
            hubBox.addView(Ui.text(this, "No GGUF models found.", 14, Ui.DIM, false));
            return;
        }
        for (final String r : repos) {
            TextView t = Ui.text(this, r, 15, Ui.ACCENT, false);
            t.setPadding(0, Ui.dp(this, 10), 0, Ui.dp(this, 10));
            t.setOnClickListener(new View.OnClickListener() {
                public void onClick(View v) {
                    loadFiles(r);
                }
            });
            hubBox.addView(t);
        }
    }

    private void loadFiles(final String repo) {
        hubBox.removeAllViews();
        hubBox.addView(Ui.text(this, "Reading " + repo + "…", 14, Ui.DIM, false));
        new Thread(new Runnable() {
            public void run() {
                try {
                    final List<Hub.Model> files = Hub.files(repo);
                    // the first file's header tells the conversation memory for all of them
                    if (!files.isEmpty()) {
                        try {
                            Gguf g = Hub.remoteMeta(files.get(0));
                            long table = g.tableBytes(files.get(0).size);
                            for (Hub.Model f : files) {
                                f.kvPerToken = g.kvBytesPerToken();
                                // other quantizations of the table: about in proportion to the file
                                f.tableBytes = files.get(0).size > 0
                                        ? (long) ((double) table * f.size / files.get(0).size) : 0;
                                f.ctxTrain = g.ctxTrain;
                                f.cannotChat = g.cannotChat();   // a repo of LoRA adapters
                                f.hybridThinking = g.name.toLowerCase(Locale.US).startsWith("qwen3")
                                        && !g.name.toLowerCase(Locale.US).contains("instruct");
                            }
                        } catch (IOException ignored) {
                            // plan with estimates
                        }
                    }
                    ui.post(new Runnable() {
                        public void run() {
                            showFiles(repo, files);
                        }
                    });
                } catch (final Exception e) {
                    hubMessage("Could not read " + repo + ": " + e.getMessage());
                }
            }
        }, "files").start();
    }

    private void showFiles(String repo, List<Hub.Model> files) {
        hubBox.removeAllViews();
        hubBox.addView(Ui.text(this, repo, 15, Ui.TEXT, true));
        if (files.isEmpty()) {
            hubBox.addView(Ui.text(this, "No model here can run in this app: it needs a chat model in a single GGUF file.", 14, Ui.DIM, false));
            return;
        }
        for (final Hub.Model f : files) {
            Planner.Plan plan = store.plan(f);
            LinearLayout r = Ui.row(this);
            LinearLayout info = Ui.column(this);
            info.addView(Ui.text(this, f.title, 14, Ui.TEXT, false));
            info.addView(Ui.text(this, Planner.gb(f.size) + (plan.fit == Planner.Fit.NO ? "" : " · " + plan.speedLabel()),
                    12, Ui.DIM, false));
            r.addView(info, new LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1));
            r.addView(Ui.badge(this, plan.fitLabel(), Ui.fitColor(plan.fit)));
            r.setPadding(0, Ui.dp(this, 8), 0, Ui.dp(this, 8));
            r.setOnClickListener(new View.OnClickListener() {
                public void onClick(View v) {
                    store.addCustom(f);
                    render();
                    startDownload(f);
                    toast("Added " + f.title + " to your models.");
                }
            });
            hubBox.addView(r);
        }
        hubBox.addView(Ui.text(this, "Tap a file to download it.", 12, Ui.DIM, false));
    }

    // ---- import -----------------------------------------------------------------------

    @Override
    protected void onActivityResult(int request, int result, Intent data) {
        if (request != PICK_FILE || result != RESULT_OK || data == null || data.getData() == null) {
            return;
        }
        final Uri uri = data.getData();
        String name = "model.gguf";
        long size = 0;
        Cursor cur = getContentResolver().query(uri, null, null, null, null);
        if (cur != null) {
            try {
                if (cur.moveToFirst()) {
                    int ni = cur.getColumnIndex(OpenableColumns.DISPLAY_NAME);
                    int si = cur.getColumnIndex(OpenableColumns.SIZE);
                    if (ni >= 0 && cur.getString(ni) != null) {
                        name = cur.getString(ni);
                    }
                    if (si >= 0) {
                        size = cur.getLong(si);
                    }
                }
            } finally {
                cur.close();
            }
        }
        if (!name.toLowerCase(Locale.US).endsWith(".gguf")) {
            toast("Pick a .gguf model file.");
            return;
        }
        final Hub.Model m = new Hub.Model(name.replaceAll("(?i)\\.gguf$", ""), "", name, size, 0, 0, "", false);
        final File dest = store.fileFor(m);
        if (size > 0 && new StatFs(dest.getParent()).getAvailableBytes() < size + 200L * 1024 * 1024) {
            toast("Not enough storage to copy this file (" + Planner.gb(size) + ").");
            return;
        }
        final Store.Job job = new Store.Job();
        job.total = size;
        synchronized (store.jobs) {
            store.jobs.put(m.key(), job);
        }
        store.addCustom(m);
        render();
        new Thread(new Runnable() {
            public void run() {
                try {
                    InputStream in = getContentResolver().openInputStream(uri);
                    if (in == null) {
                        throw new IOException("could not open the file");
                    }
                    Hub.copy(in, dest, job.total, new Hub.Progress() {
                        public void update(long done, long total) {
                            job.done = done;
                            ui.post(new Runnable() {
                                public void run() {
                                    renderSoon();
                                }
                            });
                        }
                    });
                    fillMetadata(m, dest);
                } catch (IOException e) {
                    job.error = "Import failed: " + e.getMessage();
                    store.removeCustom(m);
                    final String msg = job.error;
                    ui.post(new Runnable() {
                        public void run() {
                            toast(msg);
                        }
                    });
                }
                job.finished = true;
                ui.post(new Runnable() {
                    public void run() {
                        if (!isFinishing()) {
                            render();
                        }
                    }
                });
            }
        }, "import").start();
    }

    private void toast(String s) {
        Toast.makeText(this, s, Toast.LENGTH_LONG).show();
    }
}
