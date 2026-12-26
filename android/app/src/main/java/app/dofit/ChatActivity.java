package app.dofit;

import android.app.Activity;
import android.graphics.Canvas;
import android.graphics.Color;
import android.graphics.Paint;
import android.os.Bundle;
import android.os.Handler;
import android.os.Looper;
import android.text.Editable;
import android.text.Spanned;
import android.text.style.ForegroundColorSpan;
import android.text.style.LeadingMarginSpan;
import android.text.style.LineBackgroundSpan;
import android.text.style.RelativeSizeSpan;
import android.text.style.StyleSpan;
import android.text.TextPaint;
import android.text.style.MetricAffectingSpan;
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
    private Markdown.Live replyLive;        // shows the reply in replyView as it grows
    private boolean drawQueued;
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

        addNote("Everything runs on this phone. Long chats get slower and the model forgets the oldest messages first. "
                + "Local models can be confidently wrong: check facts that matter.");
        startEngine();
    }

    // ---- engine ----------------------------------------------------------------------

    private void startEngine() {
        if (!model.cannotChat.isEmpty()) {   // a LoRA adapter or another file that is not a whole model
            showError(model.cannotChat);
            return;
        }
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
                // tokens that came while the screen was busy are shown together
                if (!drawQueued) {
                    drawQueued = true;
                    ui.post(drawReply);
                }
            }
        });
    }

    /** Shows the reply so far. Only its end changes in the bubble, so a long answer doesn't make
     *  each new token slower to show (before, the whole answer was styled and laid out again). */
    private final Runnable drawReply = new Runnable() {
        public void run() {
            drawQueued = false;
            if (replyView == null || replyRaw.length() == 0) {
                return;
            }
            if (replyLive == null) {
                replyLive = new Markdown.Live(new Bubble(replyView));
            }
            replyLive.update(Engine.visibleReply(replyRaw.toString()));
            scrollDown();
        }
    };

    @Override
    public void onDone(final Engine.Stats s) {
        ui.post(new Runnable() {
            public void run() {
                drawReply.run();        // tokens still waiting to be shown
                if (replyView != null && replyRaw.length() == 0) {
                    replyView.setText(s.stopped ? "(stopped)" : "(no answer)");
                } else if (replyView != null) {
                    addCopyButtons(Engine.visibleReply(replyRaw.toString()));
                }
                endReply();
                if (s.genTokens >= 16 && !s.stopped && s.genTokS > 0) {
                    store.addMeasurement(Planner.bandwidthFrom(s.genTokS, model.size - model.tableBytes, model.kvPerToken, s.ctxUsed));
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
                drawReply.run();
                addNote("Error: " + text);
                endReply();
                setBusy(false);
            }
        });
    }

    @Override
    public void onExit(final int code, final boolean ready, final String tail) {
        // a file that did not load may not be a whole model (imported before Dofit checked for that)
        final String notModel = ready ? "" : Gguf.cannotChat(store.fileFor(model));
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
                endReply();
                if (!notModel.isEmpty()) {
                    showError(notModel + (tail.isEmpty() ? "" : "\n\nDetails: " + lastLines(tail, 3)));
                    return;
                }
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
        replyLive = null;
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

    private static final int CODE_BG = Color.parseColor("#16191D");

    private void endReply() {
        replyView = null;
        replyLive = null;
    }

    /** A reply's bubble, for Markdown.Live: its Markdown shown as formatting, with code blocks in
     *  a monospaced font on a darker background (without the ``` lines), `inline code` monospaced
     *  and **bold** bold. The text is edited in place, so the bubble's layout is redone only from
     *  the first changed line. */
    private final class Bubble implements Markdown.Target {
        private final Editable text;

        Bubble(TextView t) {
            t.setText("", TextView.BufferType.EDITABLE);
            text = (Editable) t.getText();
        }

        public void replace(int start, int end, CharSequence s) {
            text.replace(start, end, s);
        }

        public Object add(int style, int start, int end) {
            Object[] spans;
            if (style == Markdown.S_LANG) {
                spans = new Object[]{new ForegroundColorSpan(Ui.DIM), new RelativeSizeSpan(0.8f)};
            } else if (style == Markdown.S_BLOCK) {
                spans = new Object[]{new Mono(), new RelativeSizeSpan(0.75f), new CodeBackground(CODE_BG),
                        new LeadingMarginSpan.Standard(Ui.dp(ChatActivity.this, 8))};
            } else if (style == Markdown.S_CODE) {
                spans = new Object[]{new Mono(), new ForegroundColorSpan(Ui.ACCENT)};
            } else {
                spans = new Object[]{new StyleSpan(android.graphics.Typeface.BOLD)};
            }
            move(spans, start, end);
            return spans;
        }

        /** The styles grow with text typed at their end (SPAN_EXCLUSIVE_INCLUSIVE), so a code block
         *  still being written already covers its new line when that line is laid out; a style only
         *  set again changes nothing, because moving a font style lays out its whole range again. */
        public void move(Object made, int start, int end) {
            for (Object o : (Object[]) made) {
                if (text.getSpanStart(o) != start || text.getSpanEnd(o) != end) {
                    text.setSpan(o, start, end, Spanned.SPAN_EXCLUSIVE_INCLUSIVE);
                }
            }
        }

        public void remove(Object made) {
            for (Object o : (Object[]) made) {
                text.removeSpan(o);
            }
        }
    }

    /** The monospaced font, set directly: on some phones (Samsung) the "monospace" family name
     *  is mapped to the phone's own font, which is not monospaced. */
    private static final class Mono extends MetricAffectingSpan {
        @Override
        public void updateDrawState(TextPaint p) {
            apply(p);
        }

        @Override
        public void updateMeasureState(TextPaint p) {
            apply(p);
        }

        private static android.graphics.Typeface font;

        /** The font file itself: Samsung's font styles replace Typeface.MONOSPACE too. */
        private static android.graphics.Typeface font() {
            if (font == null) {
                for (String f : new String[]{"/system/fonts/DroidSansMono.ttf", "/system/fonts/CutiveMono.ttf"}) {
                    try {
                        if (new File(f).isFile()) {
                            font = android.graphics.Typeface.createFromFile(f);
                            break;
                        }
                    } catch (RuntimeException e) {
                        // unreadable: try the next one
                    }
                }
                if (font == null) {
                    font = android.graphics.Typeface.MONOSPACE;
                }
            }
            return font;
        }

        private static void apply(TextPaint p) {
            p.setTypeface(font());
        }
    }

    /** Fills the whole width of each code line, so a code block reads as one box. */
    private static final class CodeBackground implements LineBackgroundSpan {
        private final int color;

        CodeBackground(int color) {
            this.color = color;
        }

        @Override
        public void drawBackground(Canvas c, Paint p, int left, int right, int top, int baseline,
                                   int bottom, CharSequence text, int start, int end, int lnum) {
            int old = p.getColor();
            p.setColor(color);
            c.drawRect(left, top, right, bottom, p);
            p.setColor(old);
        }
    }

    /** Under a finished reply: a button for each code block that puts the code on the clipboard. */
    private void addCopyButtons(String reply) {
        final List<Markdown.Part> blocks = Markdown.codeBlocks(reply);
        if (blocks.isEmpty()) {
            return;
        }
        LinearLayout row = Ui.row(this);
        row.setPadding(0, 0, 0, Ui.dp(this, 4));
        for (int i = 0; i < blocks.size(); i++) {
            final Markdown.Part p = blocks.get(i);
            final android.widget.Button b = Ui.button(this, Markdown.copyLabel(p, i, blocks.size()), false, null);
            b.setTextSize(13);
            b.setOnClickListener(new View.OnClickListener() {
                public void onClick(View v) {
                    copy(p.text);
                    b.setText("Copied");
                    ui.postDelayed(new Runnable() {
                        public void run() {
                            b.setText(Markdown.copyLabel(p, blocks.indexOf(p), blocks.size()));
                        }
                    }, 2000);
                }
            });
            row.addView(b);
        }
        android.widget.HorizontalScrollView sc = new android.widget.HorizontalScrollView(this);
        sc.setHorizontalScrollBarEnabled(false);
        sc.addView(row);
        messages.addView(sc);
        scrollDown();
    }

    private void copy(String text) {
        android.content.ClipboardManager cm =
                (android.content.ClipboardManager) getSystemService(CLIPBOARD_SERVICE);
        if (cm != null) {
            cm.setPrimaryClip(android.content.ClipData.newPlainText("code", text));
        }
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
            endReply();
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
