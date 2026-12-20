FROM ubuntu:26.04

ENV PIP_BREAK_SYSTEM_PACKAGES=1
# exception-rt pins doctest v2.4.11, whose cmake_minimum_required CMake 4 rejects.
# Drop this once that submodule moves to doctest >= 2.4.12.
ENV CMAKE_POLICY_VERSION_MINIMUM=3.5

RUN apt-get update && \
    DEBIAN_FRONTEND=noninteractive \
    apt-get upgrade -y && \
    apt-get install -y tzdata && \
    echo "Etc/UTC" > /etc/timezone && \
    ln -fs /usr/share/zoneinfo/Etc/UTC /etc/localtime && \
    dpkg-reconfigure -f noninteractive tzdata && \
    apt-get install -y \
    libfmt-dev \
    git-lfs net-tools build-essential libtbb-dev \
    cmake git python3 python3-pip wget gnupg libjsoncpp-dev \
    python-is-python3 autoconf autoconf-archive automake libtool python3-dev \
    libjson-glib-dev nlohmann-json3-dev \
    gdb mold ccache libopencv-dev pybind11-dev \
    g++-16 libxsimd-dev libmsgsl-dev linux-tools-generic strace \
    && update-alternatives --install /usr/bin/gcc gcc /usr/bin/gcc-16 60 --slave /usr/bin/g++ g++ /usr/bin/g++-16 \
    && rm -rf /var/lib/apt/lists/*

RUN pip3 install meson ninja numpy opencv-python pyudev termcolor scipy pyulog pymavlink pydantic \
    pybind11 colcon-core colcon-common-extensions setuptools \
    pytest pytest-rerunfailures nanobind \
    && rm -rf /root/.cache/pip

RUN echo "alias ll='ls -l'" >> ~/.bashrc \
    && echo "alias lt='ls -ltr'" >> ~/.bashrc

# -O a file, not a pipe: sh has no pipefail, so `wget | tee` reported tee's
# status and a dropped fetch surfaced as an unsigned-repo error four commands on.
RUN wget -q --tries=3 --retry-connrefused -O /etc/apt/trusted.gpg.d/apt.llvm.org.asc \
      https://apt.llvm.org/llvm-snapshot.gpg.key \
    && gpg --show-keys /etc/apt/trusted.gpg.d/apt.llvm.org.asc > /dev/null \
    && echo "deb https://apt.llvm.org/resolute/ llvm-toolchain-resolute-23 main" > /etc/apt/sources.list.d/llvm.list \
    && apt-get update \
    # clang-tidy ships separately from clang; L12 is built around it.
    && apt-get install -y clang-23 clang-tidy-23 \
    && update-alternatives --install /usr/bin/clang clang /usr/bin/clang-23 100 \
    && update-alternatives --install /usr/bin/clang++ clang++ /usr/bin/clang++-23 100 \
    && rm -rf /var/lib/apt/lists/*

# Install nanobind - Faster bind to Python for C++
RUN git clone --depth 1 --branch v3.1.0 --recurse-submodules https://github.com/wjakob/nanobind.git \
    && cd nanobind \
    && mkdir build \
    && cd build \
    && cmake -DCMAKE_BUILD_TYPE=Release -DNB_CREATE_INSTALL_RULES=ON -DCMAKE_INSTALL_PREFIX=/usr/local .. \
    && make -j$(nproc) \
    && make install \
    && cd ../.. \
    && rm -rf nanobind \
    && mkdir -p /usr/local/lib/cmake \
    && ln -s /usr/local/nanobind/cmake /usr/local/lib/cmake/nanobind \
    && ln -s /usr/local/nanobind/include/nanobind /usr/local/include/nanobind 

WORKDIR /workspace

CMD [ "bash" ]
