# RobotFD (IROS 2026): GPU continuous Frechet distance, with an independent CPU check and a comparison
# with Frechet-CUDA (https://github.com/StefanMeintrup/Frechet-CUDA). Needs an NVIDIA GPU.
#
#   docker build -t robotfd:demo .
#   docker run --rm --gpus all robotfd:demo                                   # generated curves only
#   docker/fetch_nclt.sh <data>                                               # NCLT paths, about 250 MB
#   python3 docker/fetch_droid.py <data>/droid                                # DROID paths, downloads 2 GB, keeps 3 MB
#   docker run --rm --gpus all --ulimit stack=-1 -v <data>:/data:ro robotfd:demo           # everything
#   docker run --rm --gpus all -v <data>:/data:ro robotfd:demo python3 run_demo.py --parts droid      # one part
#   docker run --rm --gpus all -v <paths>:/data:ro robotfd:demo fd /data/a.txt /data/b.txt 3
#
# "fd" is the repository's code without changes. /opt/baseline has Frechet-CUDA with the precision of the paper.
FROM ubuntu:22.04 AS toolchain
ENV DEBIAN_FRONTEND=noninteractive
RUN echo 'Acquire::Retries "10";' > /etc/apt/apt.conf.d/80retries \
 && apt-get update && apt-get install -y --no-install-recommends ca-certificates curl gnupg git make g++ \
      libboost-chrono-dev libboost-system-dev libboost-python-dev libboost-numpy-dev python3-dev python3-numpy \
 && rm -rf /var/lib/apt/lists/*
RUN curl -fsSL --retry 10 https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2204/x86_64/3bf863cc.pub \
      | gpg --dearmor -o /usr/share/keyrings/cuda.gpg \
 && echo "deb [signed-by=/usr/share/keyrings/cuda.gpg] https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2204/x86_64/ /" \
      > /etc/apt/sources.list.d/cuda.list \
 && apt-get update && apt-get install -y --no-install-recommends cuda-nvcc-12-3 cuda-cudart-dev-12-3 \
 && rm -rf /var/lib/apt/lists/*
# The Makefile names the authors' own CUDA folder; these variables give the compilers the right one.
ENV PATH=/usr/local/cuda-12.3/bin:$PATH \
    CPATH=/usr/local/cuda-12.3/include \
    LIBRARY_PATH=/usr/local/cuda-12.3/lib64

FROM toolchain AS build
WORKDIR /src
COPY Makefile ./
COPY include include
COPY src src
RUN make -j2 && install -D fd /out/fd
COPY docker/demo/fdref.cpp .
RUN g++ -O2 -Wall -o /out/fdref fdref.cpp

FROM toolchain AS baseline
RUN git clone https://github.com/StefanMeintrup/Frechet-CUDA /baseline \
 && cd /baseline && git checkout f234618
WORKDIR /baseline
# The paper stops both programs at the float epsilon; the default here is 0.001.
RUN sed -i 's/^const distance_t eps = 0.001;/const distance_t eps = 1.1920928955078125e-07;/' src/compute_distance_wrapper.cpp \
 && grep -q 'eps = 1.19' src/compute_distance_wrapper.cpp
# Same options as its CMakeLists.txt, as direct compiler calls.
RUN nvcc -O3 -std=c++14 -arch=sm_70 -Xcompiler -fPIC -Iinclude -I/usr/include/python3.10 \
      -c src/intersection_algorithm_in_parallel.cu -o gpu.o \
 && g++ -Ofast -std=c++14 -fopenmp -fpermissive -w -fPIC -shared -D_GLIBCXX_PARALLEL -Iinclude -I/usr/include/python3.10 \
      src/compute_distance_wrapper.cpp src/curve.cpp src/geometry_basics.cpp src/frechet.cpp gpu.o \
      -lboost_python310 -lboost_numpy310 -lboost_chrono -lboost_system -lcudart -o frechet_cuda.so

FROM ubuntu:22.04
RUN echo 'Acquire::Retries "10";' > /etc/apt/apt.conf.d/80retries \
 && apt-get update && apt-get install -y --no-install-recommends python3 python3-numpy libgomp1 \
      libboost-python1.74.0 libboost-numpy1.74.0 libboost-chrono1.74.0 \
 && rm -rf /var/lib/apt/lists/* && useradd -m demo
COPY --from=toolchain /usr/local/cuda-12.3/lib64/libcudart.so.12* /usr/local/lib/
COPY --from=build /out /opt/robotfd
COPY --from=baseline /baseline/frechet_cuda.so /opt/baseline/
COPY docker/demo/run_baseline.py /opt/baseline/
COPY docker/demo/run_demo.py /opt/demo/
RUN ldconfig
ENV PATH=/opt/robotfd:$PATH PYTHONUNBUFFERED=1
WORKDIR /opt/demo
USER demo
CMD ["python3", "run_demo.py"]
