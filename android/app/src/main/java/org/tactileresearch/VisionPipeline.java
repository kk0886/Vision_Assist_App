// SPDX-License-Identifier: AGPL-3.0-or-later
package org.tactileresearch;
import android.content.Context;import android.graphics.*;
import ai.onnxruntime.*;import org.opencv.android.Utils;import org.opencv.core.*;import org.opencv.imgproc.Imgproc;
import org.json.*;import java.io.*;import java.nio.*;import java.security.*;import java.util.*;

/** Static one2many exports only; no distance, safe-side choice, network or VLM. */
public final class VisionPipeline implements AutoCloseable {
    static final int IW=384,IH=640;final OrtEnvironment env=OrtEnvironment.getEnvironment();final Model tactile; Model objects; final Context context; final JSONObject obstacleSpec;

    static final class Detection  { byte[] mask;String status="no_base_samples";float support=Float.NaN, nearby=Float.NaN;
        int base = -1, bandStart, end; boolean[] foot;
        int classId; float score; float supportScore; float[] box; boolean hit,known; String label; Detection(int c,float s,float[] b,String label){this.classId=c;this.score=s;this.box=b;this.label=label;} }
    public static final class FrameResult {public Bitmap image;public String description;public long elapsedMs;public long preNs,pavingNs,objectsNs,relationNs,renderNs;public boolean tactileVisible;
        String state, reason;
        byte[] auditMask;
        List<Detection> auditDetections, auditPaths;
    }
    final class Model implements AutoCloseable {
        OrtSession session;String input;int nc;String[] labels; final int IW,IH; final FloatBuffer buffer;
        Model(Context context,JSONObject spec)throws Exception{
            IW=spec.getInt("width"); IH=spec.getInt("height"); buffer=ByteBuffer.allocateDirect(IW*IH*3*4).order(ByteOrder.nativeOrder()).asFloatBuffer(); String filename=spec.getString("asset"),hash=spec.getString("sha256");File file=new File(context.getFilesDir(),filename);
            if(!file.exists()||!digest(file).equals(hash)){try(InputStream in=context.getAssets().open(filename);OutputStream dest=new FileOutputStream(file)){byte[] b=new byte[65536];int n;while((n=in.read(b))!=-1)dest.write(b,0,n);}}
            if(!digest(file).equals(hash))throw new IOException("Model checksum mismatch");
            try(OrtSession.SessionOptions options=new OrtSession.SessionOptions()){options.setIntraOpNumThreads(2);options.setInterOpNumThreads(1);session=env.createSession(file.getAbsolutePath(),options);}
            input=session.getInputNames().iterator().next();long[] shape=((TensorInfo)session.getInputInfo().get(input).getInfo()).getShape();if(!Arrays.equals(shape,new long[]{1,3,IH,IW}))throw new IOException("Unsupported model input");
            if(spec.optBoolean("check_one2many")&&!"False".equals(session.getMetadata().getCustomMetadata().get("end2end")))throw new IOException("Unsupported output mode");
            JSONArray a=spec.getJSONArray("labels_zh");nc=a.length();labels=new String[nc];for(int i=0;i<nc;i++)labels[i]=a.getString(i);
        }
        List<Detection> infer(FloatBuffer inputData,int w,int h,float threshold)throws Exception{
            inputData.rewind();try(OnnxTensor tensor=OnnxTensor.createTensor(env,inputData,new long[]{1,3,IH,IW});OrtSession.Result result=session.run(Collections.singletonMap(input,tensor))){
                float[][] prediction=((float[][][])result.get(0).getValue())[0];float[][][] proto=((float[][][][])result.get(1).getValue())[0];int channels=proto.length,mh=proto[0].length,mw=proto[0][0].length;
                if(prediction.length!=4+nc+channels||mh*4!=IH||mw*4!=IW)throw new IOException("Unexpected export channels");
                List<Integer> selected=new ArrayList<>();int n=prediction[0].length;float[] score=new float[n];int[] classes=new int[n];
                for(int i=0;i<n;i++){for(int c=0;c<nc;c++)if(prediction[4+c][i]>score[i]){score[i]=prediction[4+c][i];classes[i]=c;}if(score[i]>threshold)selected.add(i);}
                selected.sort((a,b)->Float.compare(score[b],score[a]));List<Detection> output=new ArrayList<>();List<float[]> kept=new ArrayList<>();double gain=Math.min((double)IH/h,(double)IW/w);int px=round((IW-round(w*gain))/2.0-.1),py=round((IH-round(h*gain))/2.0-.1);
                Mat pm=new Mat(channels,mh*mw,CvType.CV_32F);float[] flat=new float[channels*mh*mw];for(int c=0;c<channels;c++)for(int y=0;y<mh;y++)System.arraycopy(proto[c][y],0,flat,c*mh*mw+y*mw,mw);pm.put(0,0,flat);
                try{for(int i:selected){float cx=prediction[0][i],cy=prediction[1][i],bw=prediction[2][i],bh=prediction[3][i];float[] inputBox={cx-bw/2,cy-bh/2,cx+bw/2,cy+bh/2};boolean duplicate=false;for(float[] other:kept)if(iou(inputBox,other)>.7){duplicate=true;break;}if(duplicate)continue;kept.add(inputBox);if(kept.size()>300)break;
                    float[] box={clip((float)((inputBox[0]-px)/gain),w),clip((float)((inputBox[1]-py)/gain),h),clip((float)((inputBox[2]-px)/gain),w),clip((float)((inputBox[3]-py)/gain),h)};float[] coeff=new float[channels];for(int c=0;c<channels;c++)coeff[c]=prediction[4+nc+c][i];byte[] mask=restoreMask(pm,coeff,mh,mw,w,h,box);boolean nonempty=false;for(byte value:mask)if(value!=0){nonempty=true;break;}if(!nonempty)continue;
                    Detection det=new Detection(classes[i],score[i],box,labels[classes[i]]);det.mask=mask;output.add(det);
                }}finally{pm.release();}return output;
            }
        }
        public void close()throws OrtException{if(session!=null)session.close();}
    }
    public VisionPipeline(Context context)throws Exception{JSONObject manifest;try(InputStream input=context.getAssets().open("models.json");ByteArrayOutputStream bytes=new ByteArrayOutputStream()){byte[] buffer=new byte[8192];int n;while((n=input.read(buffer))!=-1)bytes.write(buffer,0,n);manifest=new JSONObject(bytes.toString("UTF-8"));}this.context=context.getApplicationContext();obstacleSpec=manifest.getJSONObject("objects");tactile=new Model(context,manifest.getJSONObject("tactile"));}
    static int round(double value){return (int)Math.rint(value);}static int gcd(int a,int b){while(b!=0){int t=a%b;a=b;b=t;}return a;}static float clip(float value,int bound){return Math.max(0,Math.min(bound,value));}
    static String digest(File file)throws Exception{MessageDigest digest=MessageDigest.getInstance("SHA-256");try(InputStream input=new FileInputStream(file)){byte[] buffer=new byte[65536];int n;while((n=input.read(buffer))!=-1)digest.update(buffer,0,n);}StringBuilder text=new StringBuilder();for(byte b:digest.digest())text.append(String.format(Locale.ROOT,"%02x",b&255));return text.toString();}
    static FloatBuffer preprocess(Bitmap bitmap,FloatBuffer output,int IW,int IH){
        Mat rgba=new Mat(),bgr=new Mat(),resized=new Mat(),padded=new Mat(),rgb=new Mat();
        try{Utils.bitmapToMat(bitmap,rgba);Imgproc.cvtColor(rgba,bgr,Imgproc.COLOR_RGBA2BGR);double gain=Math.min((double)IH/bitmap.getHeight(),(double)IW/bitmap.getWidth());int nw=round(bitmap.getWidth()*gain),nh=round(bitmap.getHeight()*gain);Imgproc.resize(bgr,resized,new Size(nw,nh),0,0,Imgproc.INTER_LINEAR);double dx=(IW-nw)/2.0,dy=(IH-nh)/2.0;Core.copyMakeBorder(resized,padded,round(dy-.1),round(dy+.1),round(dx-.1),round(dx+.1),Core.BORDER_CONSTANT,new Scalar(114,114,114));Imgproc.cvtColor(padded,rgb,Imgproc.COLOR_BGR2RGB);byte[] pixels=new byte[IW*IH*3];rgb.get(0,0,pixels);output.clear();for(int c=0;c<3;c++)for(int i=0;i<IW*IH;i++)output.put((pixels[i*3+c]&255)/255f);output.rewind();return output;}
        finally{rgba.release();bgr.release();resized.release();padded.release();rgb.release();}
    }
    static byte[] restoreMask(Mat proto,float[] coeff,int mh,int mw,int w,int h,float[] box){
        Mat coefficients=new Mat(1,coeff.length,CvType.CV_32F),product=new Mat(),empty=new Mat(),scaled=new Mat(),full=new Mat(),crop=null,grid=null;
        try{coefficients.put(0,0,coeff);Core.gemm(coefficients,proto,1,empty,0,product);grid=product.reshape(1,mh);double gain=Math.min((double)(mh*4)/h,(double)(mw*4)/w);int pad=((mh*4-round(h*gain))|(mw*4-round(w*gain)));int factor=4/gcd(4,pad|(pad/2));Imgproc.resize(grid,scaled,new Size(mw*factor,mh*factor),0,0,Imgproc.INTER_LINEAR);double g=Math.min((double)scaled.rows()/h,(double)scaled.cols()/w);int left=round((scaled.cols()-round(w*g))/2.0-.1),top=round((scaled.rows()-round(h*g))/2.0-.1);crop=scaled.submat(new org.opencv.core.Rect(left,top,round(w*g),round(h*g)));Imgproc.resize(crop,full,new Size(w,h),0,0,Imgproc.INTER_LINEAR);float[] logits=new float[w*h];full.get(0,0,logits);byte[] mask=new byte[w*h];for(int y=0;y<h;y++)for(int x=0;x<w;x++)if(logits[y*w+x]>0&&x>=box[0]&&x<box[2]&&y>=box[1]&&y<box[3])mask[y*w+x]=1;return mask;}
        finally{if(crop!=null)crop.release();if(grid!=null)grid.release();coefficients.release();product.release();empty.release();scaled.release();full.release();}
    }
    public FrameResult process(Bitmap input,boolean dual)throws Exception{
        long beginNs=android.os.SystemClock.elapsedRealtimeNanos();long started=android.os.SystemClock.elapsedRealtime();int w=input.getWidth(),h=input.getHeight();FloatBuffer data=preprocess(input,tactile.buffer,tactile.IW,tactile.IH);long preEnd=android.os.SystemClock.elapsedRealtimeNanos();List<Detection> paths=tactile.infer(data,w,h,.25f);long pavingEnd=android.os.SystemClock.elapsedRealtimeNanos();byte[] paving=new byte[w*h];for(Detection d:paths)for(int i=0;i<paving.length;i++)paving[i]|=d.mask[i];long objectStart=android.os.SystemClock.elapsedRealtimeNanos();if(dual&&objects==null)objects=new Model(context,obstacleSpec); long objectPreStart=android.os.SystemClock.elapsedRealtimeNanos(); if(dual)preprocess(input,objects.buffer,objects.IW,objects.IH); long objectPreEnd=android.os.SystemClock.elapsedRealtimeNanos(); List<Detection> detections=dual?objects.infer(objects.buffer,w,h,.25f):Collections.emptyList();long objectsEnd=android.os.SystemClock.elapsedRealtimeNanos();boolean visible=false;for(byte value:paving)if(value!=0){visible=true;break;}
        if(!detections.isEmpty()){ Mat pavingMat=new Mat(h,w,CvType.CV_8UC1),distance=new Mat(),dilated=new Mat();pavingMat.put(0,0,paving);int radius=Math.max(3,round(Math.min(h,w)*.004))|1;Mat kernel=Mat.ones(radius,radius,CvType.CV_8UC1);float[] dist=new float[w*h];byte[] near=new byte[w*h];
        try{Imgproc.distanceTransform(pavingMat,distance,Imgproc.DIST_L2,5);distance.get(0,0,dist);Imgproc.dilate(pavingMat,dilated,kernel);dilated.get(0,0,near);
            for(Detection d:detections){if(d.score<.25f){d.status="tracking_only_low_confidence";continue;}if(!visible){d.status="no_tactile_mask";continue;}boolean bottom=false;for(int x=0;x<w;x++)if(d.mask[(h-1)*w+x]!=0){bottom=true;break;}if(bottom){d.status="clipped_base_support_unknown";continue;}
                int[] hist=new int[h];int count=0,top=h;for(int y=0;y<h;y++)for(int x=0;x<w;x++)if(d.mask[y*w+x]!=0){hist[y]++;count++;top=Math.min(top,y);}if(count==0)continue;double rank=.99*(count-1);int low=(int)Math.floor(rank),high=(int)Math.ceil(rank),running=0,yl=0,yh=0;for(int y=0;y<h;y++){int before=running;running+=hist[y];if(before<=low&&running>low)yl=y;if(before<=high&&running>high){yh=y;break;}}int base=(int)(yl+(yh-yl)*(rank-low)),height=Math.max(1,base-top),band=Math.max(2,round(height*.025)),end=Math.min(h,base+Math.max(3,round(height*.025))+1);if(base>=h-2||end-base<2){d.status="clipped_base_support_unknown";continue;}boolean[] foot=new boolean[w];for(int y=Math.max(0,base-band);y<=base;y++)for(int x=0;x<w;x++)foot[x]|=d.mask[y*w+x]!=0;
                int samples=0,core=0,close=0;int margin=Math.max(2,round(Math.min(h,w)*.004));for(int y=base;y<end;y++)for(int x=0;x<w;x++)if(foot[x]){samples++;if(dist[y*w+x]>=margin)core++;if(near[y*w+x]!=0)close++;}if(samples==0)continue;d.base=base;d.bandStart=Math.max(0,base-band);d.end=end;d.foot=foot;d.support=(float)core/samples;d.nearby=(float)close/samples;if(d.support<.2f&&d.nearby>=.2f){d.status="boundary_support_unknown";continue;}d.status="image_base_proxy";d.known=true;d.hit=d.support>=.2f;
            }
        }finally{pavingMat.release();distance.release();dilated.release();kernel.release();}}
        for(Detection d:detections)d.supportScore=d.support;
        // Keep elevated carried bags/boxes uncertain, as in the desktop policy.
        for(Detection d:detections)if((d.classId==8||d.classId==9)&&d.score>=.25f){float cx=(d.box[0]+d.box[2])/2,cy=(d.box[1]+d.box[3])/2;for(Detection person:detections)if(person.classId==0&&person.score>=.25f&&cx>=person.box[0]&&cx<=person.box[2]&&cy>=person.box[1]&&cy<=person.box[3]&&d.box[3]<person.box[3]-.15f*(person.box[3]-person.box[1])){d.known=false;d.hit=false;d.status="possibly_carried_support_unknown";}}
        long relationEnd=android.os.SystemClock.elapsedRealtimeNanos();Bitmap rendered=input.copy(Bitmap.Config.ARGB_8888,true);int[] pixels=new int[w*h];rendered.getPixels(pixels,0,w,0,0,w,h);for(int i=0;i<pixels.length;i++)if(paving[i]!=0){int c=pixels[i];pixels[i]=Color.rgb((int)(Color.red(c)*.65),(int)(Color.green(c)*.65+180*.35),(int)(Color.blue(c)*.65));}rendered.setPixels(pixels,0,w,0,0,w,h);Canvas canvas=new Canvas(rendered);Paint paint=new Paint(Paint.ANTI_ALIAS_FLAG);paint.setStrokeWidth(2);paint.setTextSize(18);Set<String> names=new LinkedHashSet<>();
        for(Detection d:detections){if(d.score<.25f)continue;names.add(d.label);paint.setColor(d.hit?Color.RED:(!d.known?Color.MAGENTA:Color.CYAN));paint.setStyle(Paint.Style.STROKE);canvas.drawRect(d.box[0],d.box[1],d.box[2],d.box[3],paint);paint.setStyle(Paint.Style.FILL);canvas.drawText(d.label+" "+String.format(Locale.ROOT,"%.2f",d.score),d.box[0],Math.max(20,d.box[1]-4),paint);}
        FrameResult result = new FrameResult();
        result.tactileVisible = visible;
        result.image = rendered;
        result.auditMask = paving;
        result.auditPaths = paths;
        result.auditDetections = detections;
        if (!dual) {
            result.state = "not_run";
            result.reason = "segmentation_only";
        } else if (detections.stream().anyMatch(d -> d.hit)) {
            result.state = "on";
            result.reason = "contact_core_supported";
        } else if (!visible) {
            result.state = "unknown";
            result.reason = "no_tactile_mask";
        } else if (detections.stream().anyMatch(d -> !d.known)) {
            result.state = "unknown";
            result.reason = "unresolved_object_contact";
        } else {
            result.state = "off";
            result.reason = detections.isEmpty() ? "no_supported_detection" : "no_contact_core_overlap";
        }
        String headline = switch (result.state) {
            case "on" -> "疑似占用";
            case "off" -> "未发现占用";
            case "unknown" -> "不确定";
            default -> "未运行障碍物检测";
        };
        result.description = headline + (dual ? " · " + detections.size() + " 框" : "")
            + "\n" + (visible ? "有预测盲道区域" : "无可靠盲道掩膜");
        if (dual) {
            result.description += "\n" + (names.isEmpty() ? "未检出支持类别" : String.join("、", names));
            if (visible && result.state.equals("unknown")) {
                Set<String> reasons = new LinkedHashSet<>();
                for (Detection d : detections) {
                    if (d.known) continue;
                    reasons.add(switch (d.status) {
                        case "clipped_base_support_unknown" -> "物体底部裁切";
                        case "boundary_support_unknown" -> "接地边界证据不足";
                        case "possibly_carried_support_unknown" -> "疑似手持物";
                        default -> "接地支撑不足";
                    });
                }
                result.description += " · " + String.join("、", reasons);
            }
        }
        result.preNs = preEnd-beginNs+objectPreEnd-objectPreStart;
        result.pavingNs = pavingEnd-preEnd;
        result.objectsNs = objectsEnd-objectPreEnd;
        result.relationNs = (objectStart-pavingEnd)+(relationEnd-objectsEnd);
        result.renderNs = android.os.SystemClock.elapsedRealtimeNanos()-relationEnd;
        result.elapsedMs = android.os.SystemClock.elapsedRealtime()-started;
        return result;
    }
    static float iou(float[] a,float[] b){
        float overlap=Math.max(0,Math.min(a[2],b[2])-Math.max(a[0],b[0]))
            *Math.max(0,Math.min(a[3],b[3])-Math.max(a[1],b[1]));
        float union=(a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-overlap;
        return union>0?overlap/union:0;
    }
    public void close()throws OrtException{try{if(objects!=null)objects.close();}finally{tactile.close();}}
}

