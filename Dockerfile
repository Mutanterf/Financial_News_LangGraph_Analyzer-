FROM apache/airflow:2.8.3-python3.9

USER root

# Install Chrome dependencies for Selenium
RUN apt-get update && apt-get install -y \
    wget \
    gnupg \
    ca-certificates \
    unzip \
    && wget -q -O - https://dl.google.com/linux/linux_signing_key.pub | apt-key add - \
    && echo "deb [arch=amd64] http://dl.google.com/linux/chrome/deb/ stable main" >> /etc/apt/sources.list.d/google-chrome.list \
    && apt-get update \
    && apt-get install -y google-chrome-stable \
    && rm -rf /var/lib/apt/lists/*

# Copy files
COPY create_user.sh /create_user.sh
COPY requirements.txt /requirements.txt
RUN chmod +x /create_user.sh

USER airflow

# Install Python dependencies
RUN pip install --no-cache-dir -r /requirements.txt

# Create directories
RUN mkdir -p /opt/airflow/ml/data /opt/airflow/ml/models /opt/airflow/agents

ENTRYPOINT ["/create_user.sh"]
CMD ["airflow", "webserver"]