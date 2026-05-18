#!/bin/bash
set -e

AWS_REGION="us-east-1"
AWS_ACCOUNT=$(aws sts get-caller-identity --query Account --output text)
ECR_REPO="healthcare-fraud-detection"
LAMBDA_FUNCTION="healthcare-fraud-detector"
S3_BUCKET="healthcare-fraud-models-${AWS_ACCOUNT}"
IMAGE_URI="${AWS_ACCOUNT}.dkr.ecr.${AWS_REGION}.amazonaws.com/${ECR_REPO}:latest"

echo "Account : ${AWS_ACCOUNT}"
echo "Bucket  : ${S3_BUCKET}"
echo "Image   : ${IMAGE_URI}"
echo ""

echo "[1/6] Creating S3 bucket and uploading models..."
aws s3 mb s3://${S3_BUCKET} --region ${AWS_REGION} 2>/dev/null || echo "Bucket already exists"
aws s3 cp models/fraud_model.pkl s3://${S3_BUCKET}/models/fraud_model.pkl
aws s3 cp models/explainer.pkl   s3://${S3_BUCKET}/models/explainer.pkl
echo "Models uploaded"

echo "[2/6] Creating ECR repository..."
aws ecr create-repository --repository-name ${ECR_REPO} --region ${AWS_REGION} 2>/dev/null || echo "Repo already exists"

echo "[3/6] Building Docker image..."
docker build --platform linux/amd64 -t ${ECR_REPO}:latest .
echo "Image built"

echo "[4/6] Pushing to ECR..."
aws ecr get-login-password --region ${AWS_REGION} | \
    docker login --username AWS --password-stdin \
    ${AWS_ACCOUNT}.dkr.ecr.${AWS_REGION}.amazonaws.com
docker tag ${ECR_REPO}:latest ${IMAGE_URI}
docker push ${IMAGE_URI}
echo "Image pushed"

echo "[5/6] Creating Lambda function..."
ROLE_NAME="healthcare-fraud-lambda-role"
ROLE_ARN=$(aws iam get-role --role-name ${ROLE_NAME} --query Role.Arn --output text 2>/dev/null || echo "")

if [ -z "$ROLE_ARN" ]; then
    aws iam create-role \
        --role-name ${ROLE_NAME} \
        --assume-role-policy-document '{"Version":"2012-10-17","Statement":[{"Effect":"Allow","Principal":{"Service":"lambda.amazonaws.com"},"Action":"sts:AssumeRole"}]}'
    aws iam attach-role-policy --role-name ${ROLE_NAME} --policy-arn arn:aws:iam::aws:policy/service-role/AWSLambdaBasicExecutionRole
    aws iam attach-role-policy --role-name ${ROLE_NAME} --policy-arn arn:aws:iam::aws:policy/AmazonS3ReadOnlyAccess
    ROLE_ARN=$(aws iam get-role --role-name ${ROLE_NAME} --query Role.Arn --output text)
    echo "Waiting for role..."
    sleep 10
fi

LAMBDA_EXISTS=$(aws lambda get-function --function-name ${LAMBDA_FUNCTION} 2>/dev/null || echo "")
if [ -z "$LAMBDA_EXISTS" ]; then
    aws lambda create-function \
        --function-name ${LAMBDA_FUNCTION} \
        --package-type Image \
        --code ImageUri=${IMAGE_URI} \
        --role ${ROLE_ARN} \
        --timeout 30 \
        --memory-size 1024 \
        --environment "Variables={S3_BUCKET=${S3_BUCKET},MODEL_KEY=models/fraud_model.pkl,EXPLAINER_KEY=models/explainer.pkl}" \
        --region ${AWS_REGION}
    echo "Lambda created"
else
    aws lambda update-function-code \
        --function-name ${LAMBDA_FUNCTION} \
        --image-uri ${IMAGE_URI} \
        --region ${AWS_REGION}
    echo "Lambda updated"
fi

echo "[6/6] Creating API Gateway..."
API_ID=$(aws apigatewayv2 create-api \
    --name "fraud-detection-api" \
    --protocol-type HTTP \
    --target arn:aws:lambda:${AWS_REGION}:${AWS_ACCOUNT}:function:${LAMBDA_FUNCTION} \
    --query ApiId \
    --output text)

aws lambda add-permission \
    --function-name ${LAMBDA_FUNCTION} \
    --statement-id apigateway-invoke \
    --action lambda:InvokeFunction \
    --principal apigateway.amazonaws.com 2>/dev/null || echo "Permission already exists"

API_URL="https://${API_ID}.execute-api.${AWS_REGION}.amazonaws.com"
echo ${API_URL} > api_url.txt

echo ""
echo "================================================"
echo "  Deployment complete!"
echo "  API URL: ${API_URL}"
echo "  Test:    curl ${API_URL}/health"
echo "================================================"
