singularity shell --nv --writable-tmpfs \
  --bind /usr/lib64/libX11.so.6.3.0:/tmp/libX11.so.6.3.0 \
  --bind /usr/lib64/libGL.so.1.7.0:/tmp/libGL.so.1.7.0 \
  --bind /usr/lib64/libxcb.so.1.1.0:/tmp/libxcb.so.1.1.0 \
  --bind /usr/lib64/libGLX.so.0.0.0:/tmp/libGLX.so.0.0.0 \
  --bind /usr/lib64/libXext.so.6:/tmp/libXext.so.6 \
  --bind /usr/lib64/libgomp.so.1:/tmp/libgomp.so.1 \
  --bind /usr/lib64/libGLdispatch.so.0:/tmp/libGLdispatch.so.0 \
  --bind /usr/lib64/libXau.so.6:/tmp/libXau.so.6 \
  --bind /usr/lib64/libXrender.so.1:/tmp/libXrender.so.1 \
  --bind /home/ductran.dhmt@gmail.com/sheperd/shepherd2/tmp_scratch:/scratch/local \
  ../shepherd2.sif #jupyter notebook

mkdir -p /tmp/x11lib

ln -sf /tmp/libX11.so.6.3.0 /tmp/x11lib/libX11.so.6
ln -sf /tmp/libGL.so.1.7.0 /tmp/x11lib/libGL.so.1
ln -sf /tmp/libxcb.so.1.1.0 /tmp/x11lib/libxcb.so.1
ln -sf /tmp/libGLX.so.0.0.0 /tmp/x11lib/libGLX.so.0
ln -sf /tmp/libXext.so.6 /tmp/x11lib/libXext.so.6
ln -sf /tmp/libgomp.so.1 /tmp/x11lib/libgomp.so.1
ln -sf /tmp/libGLdispatch.so.0 /tmp/x11lib/libGLdispatch.so.0
ln -sf /tmp/libXau.so.6 /tmp/x11lib/libXau.so.6

export LD_LIBRARY_PATH="/tmp/x11lib:${LD_LIBRARY_PATH:-}"
export PATH="/home/ductran.dhmt@gmail.com/sheperd2/bin:$PATH"
export SSL_CERT_FILE=/opt/conda/ssl/cacert.pem
export REQUESTS_CA_BUNDLE=/opt/conda/ssl/cacert.pem
export CURL_CA_BUNDLE=/opt/conda/ssl/cacert.pem
export TORCHDYNAMO_SUPPRESS_ERRORS=1

source /opt/conda/etc/profile.d/conda.sh
conda activate /home/ductran.dhmt@gmail.com/sheperd2
cd sheperd
jupyter lab --no-browser --ip=0.0.0.0 --port=8888singularity shell --nv --writable-tmpfs \
  --bind /usr/lib64/libX11.so.6.3.0:/tmp/libX11.so.6.3.0 \
  --bind /usr/lib64/libGL.so.1.7.0:/tmp/libGL.so.1.7.0 \
  --bind /usr/lib64/libxcb.so.1.1.0:/tmp/libxcb.so.1.1.0 \
  --bind /usr/lib64/libGLX.so.0.0.0:/tmp/libGLX.so.0.0.0 \
  --bind /usr/lib64/libXext.so.6:/tmp/libXext.so.6 \
  --bind /usr/lib64/libgomp.so.1:/tmp/libgomp.so.1 \
  --bind /usr/lib64/libGLdispatch.so.0:/tmp/libGLdispatch.so.0 \
  --bind /usr/lib64/libXau.so.6:/tmp/libXau.so.6 \
  --bind /usr/lib64/libXrender.so.1:/tmp/libXrender.so.1 \
  --bind /home/ductran.dhmt@gmail.com/sheperd/shepherd2/tmp_scratch:/scratch/local \
  ../shepherd2.sif jupyter notebook

mkdir -p /tmp/x11lib

ln -sf /tmp/libX11.so.6.3.0 /tmp/x11lib/libX11.so.6
ln -sf /tmp/libGL.so.1.7.0 /tmp/x11lib/libGL.so.1
ln -sf /tmp/libxcb.so.1.1.0 /tmp/x11lib/libxcb.so.1
ln -sf /tmp/libGLX.so.0.0.0 /tmp/x11lib/libGLX.so.0
ln -sf /tmp/libXext.so.6 /tmp/x11lib/libXext.so.6
ln -sf /tmp/libgomp.so.1 /tmp/x11lib/libgomp.so.1
ln -sf /tmp/libGLdispatch.so.0 /tmp/x11lib/libGLdispatch.so.0
ln -sf /tmp/libXau.so.6 /tmp/x11lib/libXau.so.6

export LD_LIBRARY_PATH="/tmp/x11lib:${LD_LIBRARY_PATH:-}"
export PATH="/home/ductran.dhmt@gmail.com/sheperd2/bin:$PATH"
export SSL_CERT_FILE=/opt/conda/ssl/cacert.pem
export REQUESTS_CA_BUNDLE=/opt/conda/ssl/cacert.pem
export CURL_CA_BUNDLE=/opt/conda/ssl/cacert.pem
export TORCHDYNAMO_SUPPRESS_ERRORS=1

source /opt/conda/etc/profile.d/conda.sh
conda activate /home/ductran.dhmt@gmail.com/sheperd2
jupyter lab --no-browser --ip=0.0.0.0 --port=8888
# python generate.py --smiles "Cc1cnc(N[CH]c2ccc(C)c(F)c2)s1" --output-dir outputs/test

# python -c "import open3d as o3d; print('Open3D loaded:', o3d.__version__)"
