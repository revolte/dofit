package app.dofit;

import android.app.ActivityManager;
import android.content.Context;
import android.content.SharedPreferences;
import android.os.Build;

import java.io.File;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.concurrent.atomic.AtomicBoolean;

/** App-wide state: the phone, the models (suggested, downloaded, imported), downloads in
 *  progress and the speed measured in chats. Lives as long as the app's process. */
final class Store {
    private static Store instance;

    static synchronized Store get(Context c) {
        if (instance == null) {
            instance = new Store(c.getApplicationContext());
        }
        return instance;
    }

    /** A download or import in progress. */
    static final class Job {
        volatile long done, total;
        volatile String error;
        final AtomicBoolean cancel = new AtomicBoolean(false);
        volatile boolean finished;
    }

    final Context app;
    final SharedPreferences prefs;
    PhoneSpec phone;
    final Map<String, Job> jobs = new HashMap<String, Job>();
    private final Map<String, Hub.Model> custom = new LinkedHashMap<String, Hub.Model>();

    private Store(Context app) {
        this.app = app;
        prefs = app.getSharedPreferences("dofit", Context.MODE_PRIVATE);
        loadCustom();
        refreshPhone();
    }

    void refreshPhone() {
        PhoneSpec p = PhoneSpec.detect("");
        ActivityManager am = (ActivityManager) app.getSystemService(Context.ACTIVITY_SERVICE);
        if (am != null) {
            ActivityManager.MemoryInfo mi = new ActivityManager.MemoryInfo();
            am.getMemoryInfo(mi);
            if (mi.totalMem > 0) {
                p.ramTotal = mi.totalMem;
            }
            if (mi.availMem > 0) {
                p.ramFreeNow = mi.availMem;
            }
        }
        String maker = Build.MANUFACTURER == null ? "" : Build.MANUFACTURER;
        String model = Build.MODEL == null ? "" : Build.MODEL;
        p.device = model.toLowerCase().startsWith(maker.toLowerCase()) ? model
                : (capitalize(maker) + " " + model).trim();
        p.android = Build.VERSION.RELEASE;
        String fallback = p.chip.isEmpty() ? Build.HARDWARE : p.chip;
        p.chip = PhoneSpec.chipName(buildField("SOC_MODEL"), buildField("SOC_MANUFACTURER"), fallback);
        phone = p;
    }

    /** Build.SOC_MODEL and friends exist from Android 12; read them without needing them. */
    private static String buildField(String name) {
        try {
            Object v = Build.class.getField(name).get(null);
            return v == null ? "" : v.toString();
        } catch (Exception e) {
            return "";
        }
    }

    private static String capitalize(String s) {
        return s.isEmpty() ? s : Character.toUpperCase(s.charAt(0)) + s.substring(1);
    }

    // ---- models -------------------------------------------------------------------------

    File modelsDir() {
        File base = app.getExternalFilesDir(null);
        if (base == null) {
            base = app.getFilesDir();
        }
        File d = new File(base, "models");
        d.mkdirs();
        return d;
    }

    File fileFor(Hub.Model m) {
        String name = m.file.substring(m.file.lastIndexOf('/') + 1);
        if (!m.repo.isEmpty()) {
            name = m.repo.replace('/', '_') + "__" + name;
        }
        return new File(modelsDir(), name);
    }

    boolean isDownloaded(Hub.Model m) {
        return fileFor(m).isFile();
    }

    /** Suggested models first, then the ones added from Hugging Face or imported. */
    List<Hub.Model> models() {
        List<Hub.Model> out = new ArrayList<Hub.Model>(Hub.suggested());
        java.util.Set<String> seen = new java.util.HashSet<String>();
        for (Hub.Model m : out) {
            seen.add(m.key());
        }
        synchronized (custom) {
            for (Hub.Model m : custom.values()) {
                if (!seen.contains(m.key())) {
                    out.add(m);
                }
            }
        }
        return out;
    }

    Hub.Model find(String key) {
        for (Hub.Model m : models()) {
            if (m.key().equals(key)) {
                return m;
            }
        }
        return null;
    }

    void addCustom(Hub.Model m) {
        synchronized (custom) {
            custom.put(m.key(), m);
        }
        saveCustom();
    }

    void removeCustom(Hub.Model m) {
        synchronized (custom) {
            custom.remove(m.key());
        }
        saveCustom();
    }

    private void saveCustom() {
        StringBuilder b = new StringBuilder("[");
        synchronized (custom) {
            for (Hub.Model m : custom.values()) {
                if (b.length() > 1) {
                    b.append(',');
                }
                b.append('{')
                        .append(q("title")).append(':').append(q(m.title)).append(',')
                        .append(q("repo")).append(':').append(q(m.repo)).append(',')
                        .append(q("file")).append(':').append(q(m.file)).append(',')
                        .append(q("size")).append(':').append(m.size).append(',')
                        .append(q("kv")).append(':').append(m.kvPerToken).append(',')
                        .append(q("tbl")).append(':').append(m.tableBytes).append(',')
                        .append(q("ctx")).append(':').append(m.ctxTrain).append(',')
                        .append(q("think")).append(':').append(m.hybridThinking).append(',')
                        .append(q("lic")).append(':').append(q(m.license)).append(',')
                        .append(q("licUrl")).append(':').append(q(m.licenseUrl)).append(',')
                        .append(q("bad")).append(':').append(q(m.cannotChat))
                        .append('}');
            }
        }
        b.append(']');
        prefs.edit().putString("custom", b.toString()).apply();
    }

    private void loadCustom() {
        try {
            for (Object o : Json.arr(Json.parse(prefs.getString("custom", "[]")))) {
                Map<String, Object> f = Json.obj(o);
                Hub.Model m = new Hub.Model(Json.str(f.get("title")), Json.str(f.get("repo")),
                        Json.str(f.get("file")), Json.num(f.get("size"), 0), Json.num(f.get("kv"), 0),
                        (int) Json.num(f.get("ctx"), 0), "", Boolean.TRUE.equals(f.get("think")));
                m.tableBytes = Json.num(f.get("tbl"), 0);   // saved by 0.1.9 and later
                m.cannotChat = Json.str(f.get("bad")) == null ? "" : Json.str(f.get("bad"));   // 0.1.10
                if (Json.str(f.get("lic")) != null) {   // saved by 0.1.7 and later
                    m.license = Json.str(f.get("lic"));
                    m.licenseUrl = Json.str(f.get("licUrl")) == null ? "" : Json.str(f.get("licUrl"));
                }
                if (m.title != null && m.repo != null && m.file != null) {
                    custom.put(m.key(), m);
                }
            }
        } catch (RuntimeException e) {
            // start without the list rather than crash
        }
    }

    private static String q(String s) {
        StringBuilder b = new StringBuilder("\"");
        for (char c : s.toCharArray()) {
            if (c == '"' || c == '\\') {
                b.append('\\').append(c);
            } else if (c < 0x20) {
                b.append(String.format("\\u%04x", (int) c));
            } else {
                b.append(c);
            }
        }
        return b.append('"').toString();
    }

    // ---- speed measured in chats ---------------------------------------------------------

    double measuredBandwidth() {
        return Double.longBitsToDouble(prefs.getLong("bw", 0));
    }

    void addMeasurement(double bw) {
        if (bw <= 0) {
            return;
        }
        double old = measuredBandwidth();
        double v = old > 0 ? 0.5 * old + 0.5 * bw : bw;
        prefs.edit().putLong("bw", Double.doubleToLongBits(v)).apply();
    }

    Planner.Plan plan(Hub.Model m) {
        return Planner.plan(phone, m.size, m.kvPerToken, m.ctxTrain, measuredBandwidth(), m.tableBytes);
    }

    // ---- engine builds the CPU turned out not to run ---------------------------------------

    boolean variantFailed(String v) {
        return prefs.getBoolean("bad_" + v, false);
    }

    void markVariantFailed(String v) {
        prefs.edit().putBoolean("bad_" + v, true).apply();
    }

    boolean thinking() {
        return prefs.getBoolean("thinking", false);
    }

    void setThinking(boolean on) {
        prefs.edit().putBoolean("thinking", on).apply();
    }
}
