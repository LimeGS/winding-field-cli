# Test tooling is a derivative image; production runtime dependencies stay locked.
ARG IMAGE=winding-field:cpu
FROM ${IMAGE}
USER root
RUN retry() { n=1; until "$@"; do [ "$n" -lt 8 ] || return 1; echo "retry $n: $*" >&2; sleep $((n * 30)); n=$((n + 1)); done; } && \
    retry apt-get update -o APT::Update::Error-Mode=any && \
    retry apt-get install -y --no-install-recommends git && \
    rm -rf /var/lib/apt/lists/* && \
    uv pip install --python /opt/winding-field/bin/python pytest==8.4.2 pytest-xdist==3.8.0 build==1.2.2.post1 wheel==0.45.1 packaging==25.0 && \
    mkdir /src && \
    ln -s /opt/winding-field/lib/python3.12/site-packages/winding_field /src/winding_field
USER 10001:10001
ENTRYPOINT ["python", "-m", "pytest"]
