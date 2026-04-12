FROM python:3.10-slim
WORKDIR /app
COPY . .
RUN pip install .
EXPOSE 7860
CMD ["openenv-server"]
