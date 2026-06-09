{{- define "rag-platform.name" -}}
{{- default .Chart.Name .Values.nameOverride | trunc 63 | trimSuffix "-" -}}
{{- end -}}

{{- define "rag-platform.fullname" -}}
{{- printf "%s-%s" .Release.Name (include "rag-platform.name" .) | trunc 63 | trimSuffix "-" -}}
{{- end -}}

{{- define "rag-platform.labels" -}}
app.kubernetes.io/name: {{ include "rag-platform.name" . }}
app.kubernetes.io/instance: {{ .Release.Name }}
app.kubernetes.io/managed-by: {{ .Release.Service }}
helm.sh/chart: {{ printf "%s-%s" .Chart.Name .Chart.Version }}
{{- end -}}

{{- define "rag-platform.env" -}}
- name: RAG_ENV
  value: {{ .Values.config.env | quote }}
- name: RAG_LOG_LEVEL
  value: {{ .Values.config.logLevel | quote }}
- name: RAG_POSTGRES__DSN
  valueFrom:
    secretKeyRef:
      name: {{ include "rag-platform.fullname" . }}-secrets
      key: postgres-dsn
- name: RAG_REDIS__URL
  value: {{ .Values.config.redisUrl | quote }}
- name: RAG_PINECONE__INDEX_NAME
  value: {{ .Values.config.pineconeIndex | quote }}
- name: RAG_OPENROUTER__EMBEDDING_MODEL
  value: {{ .Values.config.embeddingModel | quote }}
- name: RAG_OPENROUTER__EMBEDDING_DIM
  value: {{ .Values.config.embeddingDim | quote }}
- name: RAG_OPENROUTER__GENERATION_MODEL
  value: {{ .Values.config.generationModel | quote }}
- name: RAG_OPENROUTER__API_KEY
  valueFrom:
    secretKeyRef:
      name: {{ include "rag-platform.fullname" . }}-secrets
      key: openrouter-api-key
- name: RAG_PINECONE__API_KEY
  valueFrom:
    secretKeyRef:
      name: {{ include "rag-platform.fullname" . }}-secrets
      key: pinecone-api-key
- name: RAG_SECURITY__TOKEN_SECRET
  valueFrom:
    secretKeyRef:
      name: {{ include "rag-platform.fullname" . }}-secrets
      key: security-token-secret
{{- end -}}
