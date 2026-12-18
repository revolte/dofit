package app.dofit;

import android.app.Activity;
import android.os.Bundle;
import android.os.Handler;
import android.os.Looper;
import android.view.Menu;
import android.view.MenuItem;
import android.view.View;
import android.view.WindowManager;
import android.widget.Button;
import android.widget.EditText;
import android.widget.LinearLayout;
import android.widget.ScrollView;
import android.widget.TextView;

import java.io.File;
import java.io.IOException;
import java.util.ArrayList;
import java.util.List;
import java.util.Locale;

/** Chat with a downloaded model, running on this phone through the llama.cpp engine. */
public class ChatActivity extends Activity implements Engine.Listener {
    private static final String SYSTEM = "You are a helpful assistant running on the user's phone. Answer clearly and briefly.";

    private Store store;
    private Hub.Model model;
    private Planner.Plan plan;
    private final Engine engine = new Engine();
    private final Handler ui = new Handler(Looper.getMainLooper());

    private TextView status;
    private LinearLayout messages;
    private ScrollView scroll;
    private EditText input;
    private Button send;

    private TextView replyView;
    private final StringBuilder replyRaw = new StringBuilder();
    private List<String> variants;
    private int variantIndex;
    private String lastSpeed = "";
    private boolean closing;

    @Override
    protected void onCreate(Bundle saved) {
        super.onCreate(saved);
        store = Store.get(this);
        model = store.find(getIntent().getStringExtra("model"));
        if (model == null || !store.isDownloaded(model)) {
            finish();
            return;
        }
        setTitle(model.title);
        getWindow().getDecorView().setBackgroundColor(Ui.BG);
        getWindow().setSoftInputMode(WindowManager.LayoutParams.SOFT_INPUT_ADJUST_RESIZE);

        LinearLayout root = Ui.column(this);
        int p = Ui.dp(this, 12);
        status = Ui.text(this, "Loading the model…", 13, Ui.DIM, false);
        status.setPadding(p, Ui.dp(this, 8), p, Ui.dp(this, 8));
        root.addView(status);

        scroll = new ScrollView(this);
        messages = Ui.column(this);
        messages.setPadding(p, 0, p, p);
        scroll.addView(messages);
        root.addView(scroll, new LinearLayout.LayoutParams(LinearLayout.LayoutParams.MATCH_PARENT, 0, 1));

        LinearLayout bar = Ui.row(this);
        bar.setPadding(p, Ui.dp(this, 6), p, Ui.dp(this, 10));
        input = new EditText(this);
        input.setHint("Message");
        input.setTextColor(Ui.TEXT);
        input.setHintTextColor(Ui.DIM);
        input.setMaxLines(5);
        bar.addView(input, new LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1));
        send = Ui.button(this, "Send", true, new View.OnClickListener() {
            public void onClick(View v) {
                onSend();
            }
        });
        bar.addView(send);
        root.addView(bar);
        setContentView(root);

        addNote("Everything runs on this phone. Long chats get slower and the model forgets the oldest messages first.");
        startEngine();
    }

    // ---- engine ----------------------------------------------------------------------

    private void startEngine() {
        store.refreshPhone();
        plan = store.plan(model);
        if (variants == null) {
            variants = new ArrayList<String>();
            for (String v : store.phone.engineVariants()) {
                if (!store.variantFailed(v) || v.equals("v8")) {
                    variants.add(v);
                }
            }
            variantIndex = 0;
        }
        String exe = getApplicationInfo().nativeLibraryDir + "/libdofit_engine_" + variants.get(variantIndex) + ".so";
        if (!new File(exe).canExecute()) {
            showError("The model engine is missing from the app's files (" + exe + "). Reinstall the APK.");
            return;
        }
        CpuLimit cpu = CpuLimit.find(store.phone.threads(), store.phone.bigCores + store.phone.littleCores,
                CpuLimit.PROGRAM);
        List<String> cmd = new ArrayList<String>(cpu.prefix);
        cmd.add(exe);
        cmd.add("-m");
        cmd.add(store.fileFor(model).getPath());
        cmd.add("-c");
        cmd.add(String.valueOf(plan.ctx));
        cmd.add("-t");
        cmd.add(String.valueOf(cpu.threads));
        setBusy(true);
        status.setText("Loading " + model.title + "…");
        try {
            engine.start(cmd, this);
            engine.setSystem(systemPrompt());
        } catch (IOException e) {
            showError("Could not start the model engine: " + e.getMessage());
        }
    }

    private String systemPrompt() {
        // Qwen3 thinks before answering unless asked not to; thinking is slow on a phone
        return model.hybridThinking && !store.thinking() ? SYSTEM + " /no_think" : SYSTEM;
    }

    @Override
    public void onReady(final int nCtx, final int threads, final long loadMs, String desc) {
        ui.post(new Runnable() {
            public void run() {
                status.setText(String.format(Locale.US, "%s · %d tokens of memory · %d threads · loaded in %.1f s",
                        model.title, nCtx, threads, loadMs / 1000.0));
                setBusy(false);
            }
        });
    }

    @Override
    public void onToken(final String text) {
        ui.post(new Runnable() {
            public void run() {
                replyRaw.append(text);
                if (replyView != null) {
                    replyView.setText(Engine.visibleReply(replyRaw.toString()));
                    scrollDown();
                }
            }
        });
    }

    @Override
    public void onDone(final Engine.Stats s) {
        ui.post(new Runnable() {
            public void run() {
                if (replyView != null && replyRaw.length() == 0) {
                    replyView.setText(s.stopped ? "(stopped)" : "(no answer)");
                }
                replyView = null;
                if (s.genTokens >= 16 && !s.stopped && s.genTokS > 0) {
                    store.addMeasurement(Planner.bandwidthFrom(s.genTokS, model.size, model.kvPerToken, s.ctxUsed));
                }
                if (!s.line().isEmpty()) {
                    lastSpeed = s.line();
                    status.setText(model.title + " · " + lastSpeed);
                }
                setBusy(false);
            }
        });
    }

    @Override
    public void onInfo(final String text) {
        if (text.equals("reset")) {
            return;
        }
        ui.post(new Runnable() {
            public void run() {
                addNote(text);
            }
        });
    }

    @Override
    public void onError(final String text) {
        ui.post(new Runnable() {
            public void run() {
                addNote("Error: " + text);
                replyView = null;
                setBusy(false);
            }
        });
    }

    @Override
    public void onExit(final int code, final boolean ready, final String tail) {
        ui.post(new Runnable() {
            public void run() {
                if (closing) {
                    return;
                }
                // an engine build this processor can't run: try the next, simpler one
                if (!ready && (code == 132 || code == 4) && variantIndex + 1 < variants.size()) {
                    store.markVariantFailed(variants.get(variantIndex));
                    variantIndex++;
                    startEngine();
                    return;
                }
                replyView = null;
                String why = Engine.exitReason(code, ready);
                showError(why + (tail.isEmpty() ? "" : "\n\nDetails: " + lastLines(tail, 3)) + "\n\nTap Restart to load it again.");
            }
        });
    }

    private static String lastLines(String s, int n) {
        String[] l = s.split("\n");
        StringBuilder b = new StringBuilder();
        for (int i = Math.max(0, l.length - n); i < l.length; i++) {
            b.append(l[i]).append('\n');
        }
        return b.toString().trim();
    }

    // ---- chat --------------------------------------------------------------------------

    private void onSend() {
        if (!engine.isReady()) {
            if (send.getText().toString().equals("Restart")) {
                startEngine();
            }
            return;
        }
        if (engine.isBusy()) {
            engine.stopReply();
            return;
        }
        String text = input.getText().toString().trim();
        if (text.isEmpty()) {
            return;
        }
        input.setText("");
        addBubble(text, true);
        replyRaw.setLength(0);
        replyView = addBubble("…", false);
        status.setText(model.title + " · reading your message…");
        engine.ask(text);
        setBusy(true);
    }

    private void setBusy(boolean busy) {
        if (!engine.isReady()) {
            send.setText(busy ? "Wait" : "Restart");
            send.setEnabled(!busy);
            return;
        }
        send.setEnabled(true);
        send.setText(busy ? "Stop" : "Send");
    }

    private void showError(String text) {
        addNote(text);
        status.setText(model.title + " · stopped");
        send.setEnabled(true);
        send.setText("Restart");
    }

    private TextView addBubble(String text, boolean user) {
        TextView t = Ui.text(this, text, 16, Ui.TEXT, false);
        t.setTextIsSelectable(true);
        t.setBackground(Ui.round(this, user ? Ui.USER_BUBBLE : Ui.BOT_BUBBLE, 14));
        int pad = Ui.dp(this, 10);
        t.setPadding(pad, pad, pad, pad);
        LinearLayout.LayoutParams lp = new LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.WRAP_CONTENT, LinearLayout.LayoutParams.WRAP_CONTENT);
        lp.setMargins(user ? Ui.dp(this, 48) : 0, Ui.dp(this, 6), user ? 0 : Ui.dp(this, 32), Ui.dp(this, 6));
        lp.gravity = user ? android.view.Gravity.END : android.view.Gravity.START;
        t.setLayoutParams(lp);
        messages.addView(t);
        scrollDown();
        return t;
    }

    private void addNote(String text) {
        TextView t = Ui.text(this, text, 13, Ui.DIM, false);
        t.setPadding(0, Ui.dp(this, 6), 0, Ui.dp(this, 6));
        messages.addView(t);
        scrollDown();
    }

    private void scrollDown() {
        scroll.post(new Runnable() {
            public void run() {
                scroll.fullScroll(View.FOCUS_DOWN);
            }
        });
    }

    // ---- menu --------------------------------------------------------------------------

    @Override
    public boolean onCreateOptionsMenu(Menu menu) {
        menu.add(0, 1, 0, "New chat");
        if (model != null && model.hybridThinking) {
            menu.add(0, 2, 0, store.thinking() ? "Answer without thinking" : "Think before answering");
        }
        return true;
    }

    @Override
    public boolean onPrepareOptionsMenu(Menu menu) {
        MenuItem t = menu.findItem(2);
        if (t != null) {
            t.setTitle(store.thinking() ? "Answer without thinking (faster)" : "Think before answering (slower)");
        }
        return true;
    }

    @Override
    public boolean onOptionsItemSelected(MenuItem item) {
        if (item.getItemId() == 1 || item.getItemId() == 2) {
            if (item.getItemId() == 2) {
                store.setThinking(!store.thinking());
            }
            if (engine.isBusy()) {
                engine.stopReply();
            }
            messages.removeAllViews();
            replyView = null;
            engine.setSystem(systemPrompt());
            addNote(item.getItemId() == 2
                    ? (store.thinking() ? "The model now thinks before answering. New chat started."
                    : "The model now answers without thinking. New chat started.")
                    : "New chat started.");
            return true;
        }
        return super.onOptionsItemSelected(item);
    }

    @Override
    protected void onDestroy() {
        closing = true;
        engine.stop();
        super.onDestroy();
    }
}
