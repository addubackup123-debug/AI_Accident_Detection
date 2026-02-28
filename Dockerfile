# Use Python 3.9
FROM python:3.9

# Set working directory to /code
WORKDIR /code

# Copy the requirements file into the container at /code
COPY ./requirements.txt /code/requirements.txt

# Install the requirements (This fixes your error!)
RUN pip install --no-cache-dir --upgrade -r /code/requirements.txt

# Copy the rest of the code
COPY . .

# Create folder for uploads to avoid permission errors
RUN mkdir -p uploads && chmod 777 uploads

# Expose the correct port
EXPOSE 7860

# Command to run the app
CMD ["python", "app.py"]