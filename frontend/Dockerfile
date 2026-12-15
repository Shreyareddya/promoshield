FROM node:22-alpine AS builder

WORKDIR /app

COPY package.json package-lock.json* ./
RUN npm ci

COPY . .
ARG VITE_USE_MOCKS=false
ARG VITE_API_BASE=/api
ENV VITE_USE_MOCKS=${VITE_USE_MOCKS}
ENV VITE_API_BASE=${VITE_API_BASE}
RUN npm run build

FROM nginx:alpine

COPY --from=builder /app/dist /usr/share/nginx/html
COPY nginx.conf /etc/nginx/conf.d/default.conf

EXPOSE 80

CMD ["nginx", "-g", "daemon off;"]
