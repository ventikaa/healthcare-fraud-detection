FROM public.ecr.aws/lambda/python:3.10
COPY requirements_lambda.txt .
RUN pip install --no-cache-dir -r requirements_lambda.txt
COPY app.py .
CMD ["app.handler"]
