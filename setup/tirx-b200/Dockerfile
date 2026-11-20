FROM nvidia/cuda:13.2.0-devel-ubuntu24.04@sha256:f9492f2eea77fbc3d0c14fa8738f35946b42da72917bf5959d284ca39b4f209a
ENV DEBIAN_FRONTEND=noninteractive PIP_DISABLE_PIP_VERSION_CHECK=1
RUN apt-get update && apt-get install -y --no-install-recommends python3 python3-venv python3-dev build-essential git ripgrep ca-certificates curl && rm -rf /var/lib/apt/lists/*
RUN python3 -m venv /opt/venv
ENV PATH=/opt/venv/bin:/usr/local/cuda/bin:$PATH
COPY setup/tirx-b200/requirements-harness.lock /opt/requirements-harness.lock
RUN pip install 'pip==26.2' && pip install -r /opt/requirements-harness.lock
RUN tirx-harness skills install --dest /opt/tirx-docs --no-fetch && pip freeze > /opt/python-freeze.txt
COPY setup/tirx-b200/native_reference.py /opt/tirx-docs/local/native_reference.py
COPY setup/tirx-b200/docs /opt/tirx-docs/local
COPY setup/tirx-b200/b200_worker.py setup/tirx-b200/factory_contract.py setup/tirx-b200/exploration_contract.py setup/tirx-b200/zoo_reference.py /opt/trusted/
COPY setup/tirx-b200/native_reference.py /opt/trusted/native_reference.py
RUN chmod -R a+rX /opt/tirx-docs /opt/trusted && mkdir -p /workspace && chmod 1777 /workspace
ENV HOME=/workspace TVM_FFI_CACHE_DIR=/tmp/tvm-ffi TVM_CACHE_DIR=/tmp/tvm-cache OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
WORKDIR /workspace
CMD ["/bin/sh"]
