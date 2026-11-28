# Hugging Face Space (Docker SDK, free CPU basic) for DeepCSAT.
# The Space holds only this file: the build pulls the app from GitHub,
# so the 20 MB dataset never has to be uploaded to the Space.
FROM python:3.12-slim

RUN apt-get update && apt-get install -y --no-install-recommends git \
    && rm -rf /var/lib/apt/lists/*

# Spaces run the container as user 1000.
RUN useradd -m -u 1000 user
USER user
ENV HOME=/home/user PATH=/home/user/.local/bin:$PATH
WORKDIR /home/user

RUN git clone --depth 1 https://github.com/pranatipradhanwork-alt/DeepCSAT-Ecommerce-CSAT-Prediction.git app
WORKDIR /home/user/app
RUN pip install --no-cache-dir --user -r requirements.txt

EXPOSE 7860
CMD ["streamlit", "run", "app/streamlit_app.py", \
     "--server.port=7860", "--server.address=0.0.0.0", \
     "--server.headless=true", "--server.enableXsrfProtection=false", \
     "--browser.gatherUsageStats=false"]
