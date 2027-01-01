FROM python:3.12-slim

WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1

COPY pyproject.toml README.md ./
COPY shadowcache ./shadowcache
COPY benchmarks ./benchmarks

RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir -e ".[jit,embed]"

EXPOSE 8080
ENTRYPOINT ["shadowcache"]
CMD ["serve", "--upstream", "http://vllm:8000", "--host", "0.0.0.0", "--port", "8080", "--policy", "shadowcache"]
