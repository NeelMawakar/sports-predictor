# One image that builds the data and serves the app.
#   docker build -t sports-predictor .
#   docker run -p 4000:4000 -v sports-predictor-data:/app/data sports-predictor
# The first start downloads the open datasets and trains the models (several
# minutes) into the /app/data volume; later starts reuse it.

FROM node:24-slim AS web
WORKDIR /app/web
COPY web/package.json web/package-lock.json ./
RUN npm ci
COPY web/ ./
RUN npm run build

FROM node:24-slim AS server
WORKDIR /app/server
COPY server/package.json server/package-lock.json ./
RUN npm ci
COPY server/ ./
RUN npm run build && npm prune --omit=dev

FROM python:3.12-slim
# Node runs the API; the Python pipeline builds the database.
COPY --from=node:24-slim /usr/local/bin/node /usr/local/bin/node
WORKDIR /app
COPY pyproject.toml ./
COPY predictor/ predictor/
RUN pip install --no-cache-dir .
COPY --from=server /app/server/package.json server/package.json
COPY --from=server /app/server/node_modules server/node_modules
COPY --from=server /app/server/dist server/dist
COPY --from=web /app/web/dist web/dist
COPY docker/entrypoint.sh /usr/local/bin/entrypoint.sh
RUN chmod +x /usr/local/bin/entrypoint.sh \
    && useradd --create-home app \
    && mkdir -p /app/data && chown app /app/data
USER app
ENV HOST=0.0.0.0 PORT=4000 TF_CPP_MIN_LOG_LEVEL=2
VOLUME /app/data
EXPOSE 4000
HEALTHCHECK --interval=30s --timeout=5s --start-period=1800s \
    CMD node -e "fetch('http://127.0.0.1:'+process.env.PORT+'/api/health').then(r=>process.exit(r.ok?0:1),()=>process.exit(1))"
ENTRYPOINT ["entrypoint.sh"]
CMD ["serve"]
