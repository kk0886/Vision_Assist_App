package org.tactileresearch;

import android.graphics.Bitmap;
import android.graphics.Color;
import java.io.IOException;
import java.io.OutputStream;
import java.nio.charset.StandardCharsets;
import java.util.List;
import java.util.zip.ZipEntry;
import java.util.zip.ZipOutputStream;
import org.json.JSONArray;
import org.json.JSONObject;

final class FrameAudit {
    static void write(OutputStream output, Bitmap input, VisionPipeline.FrameResult result,
                      String source, long timestampNs, double processingMs, String timing, long wallTimeMs, String issue) throws Exception {
        try (ZipOutputStream zip = new ZipOutputStream(output)) {
            int width = input.getWidth(), height = input.getHeight();
            JSONObject report = new JSONObject()
                .put("schema", 2).put("source", source).put("elapsed_realtime_ns", timestampNs)
                .put("capture_epoch_ms", wallTimeMs).put("problem_type", issue).put("timing", timing)
                .put("tactile_model", "A_control_416").put("tactile_model_sha256", "266d9190277d8dda4b1c971a4b9f22ef01fa946425e4e57e1696334ae76db8e1")
                .put("confidence_threshold", 0.25).put("mask_probability_threshold", 0.5)
                .put("width", width).put("height", height)
                .put("state", result.state).put("reason", result.reason)
                .put("description", result.description).put("processing_ms", processingMs)
                .put("tactile_pixels", nonzero(result.auditMask))
                .put("paths", detections(result.auditPaths, false))
                .put("objects", detections(result.auditDetections, true))
                .put("tactile_mask", "tactile.png");
            zip.putNextEntry(new ZipEntry("report.json"));
            zip.write(report.toString(2).getBytes(StandardCharsets.UTF_8));
            zip.closeEntry();
            writeBitmap(zip, "original.png", input);
            writeBitmap(zip, "overlay.png", result.image);
            Bitmap mask = Bitmap.createBitmap(width, height, Bitmap.Config.ARGB_8888);
            try {
                int[] pixels = new int[width * height];
                writeMask(zip, "tactile.png", result.auditMask, mask, pixels);
                for (int i = 0; i < result.auditDetections.size(); i++) {
                    writeMask(zip, objectMaskName(i), result.auditDetections.get(i).mask, mask, pixels);
                }
            } finally {
                mask.recycle();
            }
        }
    }

    private static JSONArray detections(List<VisionPipeline.Detection> detections, boolean objects)
            throws Exception {
        JSONArray rows = new JSONArray();
        for (int i = 0; i < detections.size(); i++) {
            var d = detections.get(i);
            JSONArray coords = new JSONArray();
            for (float value : d.box) coords.put((double) value);
            JSONObject row = new JSONObject().put("class_id", d.classId).put("label", d.label)
                .put("box", coords).put("score", (double) d.score);
            if (objects) {
                row.put("state", d.hit ? "on" : d.known ? "off" : "unknown");
                row.put("status", d.status);
                row.put("instance_mask", objectMaskName(i));
                row.put("core_coverage", d.foot == null ? JSONObject.NULL : (double) d.support);
                row.put("nearby_coverage", d.foot == null ? JSONObject.NULL : (double) d.nearby);
                if (d.foot != null) {
                    JSONArray xs = new JSONArray();
                    for (int x = 0; x < d.foot.length; x++) if (d.foot[x]) xs.put(x);
                    row.put("samples", new JSONObject().put("x_px", xs)
                        .put("foot_band_start_y", d.bandStart).put("base_y", d.base)
                        .put("end_y_exclusive", d.end).put("count", xs.length() * (d.end - d.base)));
                } else {
                    row.put("samples", JSONObject.NULL);
                }
            }
            rows.put(row);
        }
        return rows;
    }

    private static int nonzero(byte[] mask) {
        int count = 0;
        for (byte pixel : mask) if (pixel != 0) count++;
        return count;
    }

    private static String objectMaskName(int index) { return "object_" + index + ".png"; }

    private static void writeMask(ZipOutputStream zip, String filename, byte[] bytes, Bitmap mask,
                                  int[] pixels) throws IOException {
        int width = mask.getWidth(), height = mask.getHeight();
        for (int i = 0; i < bytes.length; i++) pixels[i] = bytes[i] == 0 ? Color.BLACK : Color.WHITE;
        mask.setPixels(pixels, 0, width, 0, 0, width, height);
        writeBitmap(zip, filename, mask);
    }

    private static void writeBitmap(ZipOutputStream zip, String filename, Bitmap image) throws IOException {
        zip.putNextEntry(new ZipEntry(filename));
        if (!image.compress(Bitmap.CompressFormat.PNG, 100, zip)) throw new IOException("PNG export failed");
        zip.closeEntry();
    }

    private FrameAudit() {}
}
