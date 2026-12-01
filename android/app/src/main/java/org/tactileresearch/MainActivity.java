package org.tactileresearch;

import android.Manifest;
import android.content.pm.ApplicationInfo;
import android.content.pm.PackageManager;
import android.graphics.Bitmap;
import android.graphics.BitmapFactory;
import android.graphics.ImageDecoder;
import android.graphics.Matrix;
import android.os.Bundle;
import android.net.Uri;
import android.os.SystemClock;
import android.util.Log;
import android.widget.Button;
import android.widget.ImageView;
import android.widget.LinearLayout;
import android.widget.TextView;
import android.widget.Switch;
import android.widget.Toast;
import androidx.activity.ComponentActivity;
import androidx.activity.result.contract.ActivityResultContracts;
import androidx.camera.core.CameraSelector;
import androidx.camera.core.ImageAnalysis;
import androidx.camera.core.ImageProxy;
import androidx.camera.lifecycle.ProcessCameraProvider;
import androidx.core.graphics.Insets;
import androidx.core.view.ViewCompat;
import androidx.core.view.WindowInsetsCompat;
import java.io.File;
import java.io.FileOutputStream;
import java.io.IOException;
import java.util.Arrays;
import java.util.Locale;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import org.opencv.android.OpenCVLoader;

public final class MainActivity extends ComponentActivity {
    private final ExecutorService worker = Executors.newSingleThreadExecutor();
    private VisionPipeline pipeline;
    private ProcessCameraProvider camera;
    private ImageView view;
    private TextView status;
    private volatile int generation;
    private volatile boolean dual = true;
    private Switch overlayToggle;
    private Button exportButton;
    private Snapshot latest, pendingExport;
    private record Snapshot(Bitmap original, VisionPipeline.FrameResult result,
                            String source, long timestampNs, double processingMs, String timing,
                            long wallTimeMs, String issue) {
        void write(java.io.OutputStream output) throws Exception {
            FrameAudit.write(output, original, result, source, timestampNs, processingMs, timing, wallTimeMs, issue);
        }

    }
    private final double[] latency = new double[120];
    private long firstFrame;
    private int completed;
    private final androidx.activity.result.ActivityResultLauncher<String> permission =
        registerForActivityResult(new ActivityResultContracts.RequestPermission(), allowed -> {
            if (allowed) openCamera(); else status.setText("相机权限未授予");
        });
    private final androidx.activity.result.ActivityResultLauncher<String> photo =
        registerForActivityResult(new ActivityResultContracts.GetContent(), uri -> {
            if (uri == null) return;
            int mode = generation;
            worker.execute(() -> {
                try {
                    Bitmap bitmap = decodePhoto(ImageDecoder.createSource(getContentResolver(), uri));
                    try { render(bitmap, SystemClock.elapsedRealtimeNanos(), mode, "photo"); }
                    finally { bitmap.recycle(); }
                } catch (Exception error) { report(error, mode, false); }
            });
        });

    private final androidx.activity.result.ActivityResultLauncher<String> auditDocument =
        registerForActivityResult(new ActivityResultContracts.CreateDocument("application/zip"), uri -> {
            Snapshot frame = pendingExport;
            pendingExport = null;
            exportButton.setEnabled(latest != null);
            if (uri != null && frame != null) worker.execute(() -> exportAudit(frame, uri));
        });

    @Override public void onCreate(Bundle state) {
        super.onCreate(state);
        LinearLayout layout = new LinearLayout(this);
        layout.setOrientation(LinearLayout.VERTICAL);
        Button image = new Button(this);
        image.setText("静态图片推理");
        image.setOnClickListener(v -> {
            stopCamera();
            clearFrame("请选择原始图片");
            photo.launch("image/*");
        });
        Button start = new Button(this);
        start.setText("实时相机推理");
        start.setOnClickListener(v -> {
            if (checkSelfPermission(Manifest.permission.CAMERA) == PackageManager.PERMISSION_GRANTED) openCamera();
            else permission.launch(Manifest.permission.CAMERA);
        });
        Button stop = new Button(this);
        stop.setText("停止相机");
        stop.setOnClickListener(v -> { stopCamera(); status.append("\n相机已停止"); });
        status = new TextView(this);
        status.setText("盲道障碍物检测 · 请选择样图、图片或相机");
        view = new ImageView(this);
        view.setScaleType(ImageView.ScaleType.FIT_CENTER);
        layout.addView(image);
        Button sample = new Button(this);
        sample.setText("固定样图推理");
        sample.setOnClickListener(v -> {
            stopCamera();
            clearFrame(modePrompt());
            int mode = generation;
            worker.execute(() -> {
                try (var stream = getAssets().open("sample.jpg")) {
                    Bitmap bitmap = BitmapFactory.decodeStream(stream);
                    if (bitmap == null) throw new IllegalStateException("样图无法解码");
                    try { render(bitmap, SystemClock.elapsedRealtimeNanos(), mode, "fixed_sample"); }
                    finally { bitmap.recycle(); }
                } catch (Exception error) { report(error, mode, false); }
            });
        });
        layout.addView(sample);
        layout.addView(start);
        layout.addView(stop);
        Switch modeToggle = new Switch(this);
        modeToggle.setText("盲道障碍物检测");
        modeToggle.setChecked(true);
        modeToggle.setOnCheckedChangeListener((button, checked) -> {
            stopCamera();
            dual = checked;
            modeToggle.setText(checked ? "盲道障碍物检测" : "仅盲道分割");
            clearFrame(modePrompt());
        });
        overlayToggle = new Switch(this);
        overlayToggle.setText("预测盲道区域（绿色）");
        overlayToggle.setChecked(true);
        overlayToggle.setOnCheckedChangeListener((button, checked) -> showLatest());
        exportButton = new Button(this);
        exportButton.setText("导出当前帧审计");
        exportButton.setEnabled(false);
        exportButton.setOnClickListener(v -> {
            if (latest == null || pendingExport != null) return;
            Snapshot chosen = latest;
            String[] issues = {"普通路面误检", "真实盲道漏检", "盲道边界不准确", "障碍物判断错误", "正常识别", "其他问题"};
            new android.app.AlertDialog.Builder(this).setTitle("记录问题类型").setItems(issues, (dialog, index) -> {
                if (pendingExport != null) return;
                pendingExport = new Snapshot(chosen.original, chosen.result, chosen.source, chosen.timestampNs,
                    chosen.processingMs, chosen.timing, chosen.wallTimeMs, issues[index]);
                exportButton.setEnabled(false);
                auditDocument.launch("tactile-" + chosen.wallTimeMs + ".zip");
            }).show();
        });
        layout.addView(modeToggle);
        layout.addView(overlayToggle);
        layout.addView(exportButton);
        layout.addView(status);
        layout.addView(view, new LinearLayout.LayoutParams(-1,0,1));
        ViewCompat.setOnApplyWindowInsetsListener(layout, (v, insets) -> {
            Insets bars = insets.getInsets(WindowInsetsCompat.Type.systemBars()
                | WindowInsetsCompat.Type.displayCutout());
            v.setPadding(bars.left, bars.top, bars.right, bars.bottom);
            return insets;
        });
        setContentView(layout);

        String replay = getIntent().getStringExtra("audit_replay");
        if ((getApplicationInfo().flags & ApplicationInfo.FLAG_DEBUGGABLE) != 0
                && replay != null && replay.matches("[a-zA-Z0-9_-]{1,64}")) {
            int mode = generation;
            worker.execute(() -> replay(replay, mode));
        }
    }

    private String modePrompt() {
        return dual ? "盲道障碍物检测 · 请选择样图、图片或相机"
            : "仅盲道分割 · 未运行障碍物检测";
    }

    private void clearFrame(String message) {
        latest = null;
        showLatest();
        exportButton.setEnabled(false);
        status.setText(message);
    }

    private void showLatest() {
        view.setImageBitmap(latest == null ? null
            : overlayToggle.isChecked() ? latest.result.image : latest.original);
    }

    private void exportAudit(Snapshot frame, Uri uri) {
        try (var output = getContentResolver().openOutputStream(uri)) {
            if (output == null) throw new IOException("无法打开导出文件");
            frame.write(output);
            Log.i("TactileDual", "AUDIT_EXPORTED " + frame.timestampNs);
            runOnUiThread(() -> Toast.makeText(this, "已导出同帧审计", Toast.LENGTH_SHORT).show());
        } catch (Exception error) {
            Log.e("TactileDual", "Audit export failed", error);
            runOnUiThread(() -> Toast.makeText(this, "审计导出失败", Toast.LENGTH_LONG).show());
        }
    }

    private static Bitmap decodePhoto(ImageDecoder.Source source) throws IOException {
        return ImageDecoder.decodeBitmap(source, (decoder, info, src) -> {
            decoder.setAllocator(ImageDecoder.ALLOCATOR_SOFTWARE);
            int width = info.getSize().getWidth(), height = info.getSize().getHeight();
            float scale = Math.min(1f, 960f / Math.max(width, height));
            decoder.setTargetSize(Math.max(1, Math.round(width * scale)),
                Math.max(1, Math.round(height * scale)));
        });
    }

    private void replay(String id, int mode) {
        File inputFile = new File(getFilesDir(), "replay_" + id + ".png");
        try {
            Bitmap input = decodePhoto(ImageDecoder.createSource(inputFile));
            Snapshot frame;
            try {
                frame = render(input, SystemClock.elapsedRealtimeNanos(), mode, "replay:" + id);
            } finally {
                input.recycle();
            }
            File file = new File(getFilesDir(), "audit_" + id + ".zip");
            try (var output = new FileOutputStream(file)) { frame.write(output); }
            Log.i("TactileDual", "AUDIT_WRITTEN " + id);
        } catch (Exception error) {
            report(error, mode, false);
        }
    }

    private void stopCamera() {
        generation++;
        if (camera != null) camera.unbindAll();
    }

    private void openCamera() {
        stopCamera();
        int mode = generation;
        clearFrame(dual ? "相机启动中" : "相机启动中 · 未运行障碍物检测");
        worker.execute(() -> { completed = 0; firstFrame = 0; });
        var future = ProcessCameraProvider.getInstance(this);
        future.addListener(() -> {
            if (generation != mode || isDestroyed()) return;
            try {
                camera = future.get();
                ImageAnalysis analysis = new ImageAnalysis.Builder()
                    .setBackpressureStrategy(ImageAnalysis.STRATEGY_KEEP_ONLY_LATEST)
                    .setOutputImageFormat(ImageAnalysis.OUTPUT_IMAGE_FORMAT_RGBA_8888).build();
                analysis.setAnalyzer(worker, frame -> analyze(frame, mode));
                camera.bindToLifecycle(this, CameraSelector.DEFAULT_BACK_CAMERA, analysis);
            } catch (Exception error) { report(error, mode, true); }
        }, getMainExecutor());
    }

    private void analyze(ImageProxy frame, int mode) {
        Bitmap original = null, rotated = null;
        long start = SystemClock.elapsedRealtimeNanos();
        try {
            if (generation != mode) return;
            original = frame.toBitmap();
            Matrix rotate = new Matrix();
            rotate.postRotate(frame.getImageInfo().getRotationDegrees());
            rotated = Bitmap.createBitmap(original, 0, 0, original.getWidth(), original.getHeight(), rotate, true);
            render(rotated, start, mode, "camera");
        } catch (Exception error) { report(error, mode, true); }
        finally {
            if (rotated != null && rotated != original) rotated.recycle();
            if (original != null) original.recycle();
            frame.close();
        }
    }

    private Snapshot render(Bitmap bitmap, long start, int mode, String source) throws Exception {
        boolean live = source.equals("camera");
        boolean dualMode = dual;
        long timestamp = start;
        if (pipeline == null) {
            if (!OpenCVLoader.initLocal()) throw new IllegalStateException("OpenCV 加载失败");
            pipeline = new VisionPipeline(this);
            start = SystemClock.elapsedRealtimeNanos();
        }
        VisionPipeline.FrameResult result = pipeline.process(bitmap, dualMode);
        Bitmap original = bitmap.copy(Bitmap.Config.ARGB_8888, false);
        long end = SystemClock.elapsedRealtimeNanos();
        double ms = (end-start)/1e6;
        String stats;
        if (live) {
            if (completed == 0) firstFrame = end;
            latency[completed % latency.length] = ms;
            completed++;
            int count = Math.min(completed, latency.length);
            double[] sorted = Arrays.copyOf(latency, count);
            Arrays.sort(sorted);
            double average = Arrays.stream(sorted).average().orElse(0);
            double fps = completed < 2 ? 0 : (completed-1)*1e9/(end-firstFrame);
            stats = String.format(Locale.ROOT, "处理 %.1f FPS · 平均 %.1f ms · P95 %.1f ms · %d 帧",
                fps, average, sorted[(int)Math.ceil(count*.95)-1], completed);

        } else {
            stats = String.format(Locale.ROOT, "静态处理 %.1f ms", ms);

        }
        String displayTiming = stats;
        stats = (dualMode?"dual ":"single ")+stats+String.format(Locale.ROOT,
            " · pre %.1f A %.1f det %.1f relation %.1f render %.1f ms · %dx%d · %s",
            result.preNs/1e6,result.pavingNs/1e6,result.objectsNs/1e6,result.relationNs/1e6,
            result.renderNs/1e6,bitmap.getWidth(),bitmap.getHeight(),result.description.replace('\n',' '));
        if (!live || completed==1 || completed%30==0) Log.i("TactileDual",stats);
         Snapshot snapshot = new Snapshot(original, result, source, timestamp, ms, stats, System.currentTimeMillis(), "未分类");
        String displayStats = result.description + "\n" + displayTiming;
        runOnUiThread(() -> {
            if (generation != mode || isDestroyed()) return;
            latest = snapshot;
            showLatest();
            exportButton.setEnabled(pendingExport == null);
            status.setText(displayStats);
        });
        return snapshot;
    }

    private void report(Exception error, int mode, boolean live) {
        Log.e("TactileA", "Inference or camera failed", error);
        runOnUiThread(() -> {
            if (generation != mode || isDestroyed()) return;
            if (live) stopCamera();
            status.setText("运行失败 · " + error.getMessage());
        });
    }

    @Override protected void onDestroy() {
        stopCamera();
        worker.execute(() -> {
            if (pipeline != null) try { pipeline.close(); }
            catch (Exception error) { Log.e("TactileA", "Closing model", error); }
        });
        worker.shutdown();
        super.onDestroy();
    }
}


