@description('Azure Container Registry that already contains the application image.')
param registryName string

@description('Fully-qualified image, for example registry.azurecr.io/voice-reply:20260824.')
param image string

@description('Container App and managed environment name prefix.')
param appName string = 'voice-reply'

@description('Azure region. GPT Live deployments currently make Sweden Central the preferred default.')
param location string = 'swedencentral'

@secure()
param speechKey string
param speechEndpoint string

@secure()
param transcriptionKey string
param transcriptionEndpoint string
param transcriptionDeployment string = 'gpt-live-transcribe'

@secure()
param openAiKey string
param openAiEndpoint string
param openAiDeployment string = 'gpt-5.6-sol'
@secure()
param openAiRouterKey string = ''
param openAiRouterEndpoint string = ''
param openAiRouterDeployment string = 'gpt-5.6-luna'

param companyRagEnabled bool = false
param searchEndpoint string = ''
param searchIndex string = 'turnb-knowledge'
@secure()
param searchKey string = ''
param embeddingDeployment string = 'text-embedding-3-large'

resource registry 'Microsoft.ContainerRegistry/registries@2023-07-01' existing = {
  name: registryName
}

resource pullIdentity 'Microsoft.ManagedIdentity/userAssignedIdentities@2023-01-31' = {
  name: '${appName}-pull'
  location: location
}

resource acrPull 'Microsoft.Authorization/roleAssignments@2022-04-01' = {
  name: guid(registry.id, pullIdentity.id, 'acr-pull')
  scope: registry
  properties: {
    principalId: pullIdentity.properties.principalId
    principalType: 'ServicePrincipal'
    roleDefinitionId: subscriptionResourceId(
      'Microsoft.Authorization/roleDefinitions',
      '7f951dda-4ed3-4680-a7ca-43fe172d538d'
    )
  }
}

resource environment 'Microsoft.App/managedEnvironments@2024-03-01' = {
  name: '${appName}-env'
  location: location
  properties: {}
}

resource containerApp 'Microsoft.App/containerApps@2024-03-01' = {
  name: appName
  location: location
  identity: {
    type: 'UserAssigned'
    userAssignedIdentities: {
      '${pullIdentity.id}': {}
    }
  }
  properties: {
    managedEnvironmentId: environment.id
    configuration: {
      activeRevisionsMode: 'Single'
      ingress: {
        external: true
        targetPort: 8000
        transport: 'auto'
        allowInsecure: false
      }
      registries: [
        {
          server: registry.properties.loginServer
          identity: pullIdentity.id
        }
      ]
      secrets: concat([
        { name: 'speech-key', value: speechKey }
        { name: 'transcription-key', value: transcriptionKey }
        { name: 'openai-key', value: openAiKey }
      ], !empty(openAiRouterKey) ? [
        { name: 'openai-router-key', value: openAiRouterKey }
      ] : [], companyRagEnabled ? [
        { name: 'search-key', value: searchKey }
      ] : [])
    }
    template: {
      containers: [
        {
          name: 'voice-reply'
          image: image
          resources: {
            cpu: json('1.0')
            memory: '2Gi'
          }
          env: concat([
            { name: 'PORT', value: '8000' }
            { name: 'CLOUD_MAX_SESSIONS', value: '25' }
            { name: 'SPEECH_KEY', secretRef: 'speech-key' }
            { name: 'SPEECH_ENDPOINT', value: speechEndpoint }
            { name: 'TRANSCRIPTION_PROVIDER', value: 'azure_openai' }
            { name: 'AZURE_TRANSCRIPTION_API_KEY', secretRef: 'transcription-key' }
            { name: 'AZURE_TRANSCRIPTION_ENDPOINT', value: transcriptionEndpoint }
            { name: 'AZURE_TRANSCRIPTION_DEPLOYMENT', value: transcriptionDeployment }
            { name: 'OPENAI_TRANSCRIPTION_DELAY', value: 'low' }
            { name: 'LOCAL_VAD_SILENCE_MS', value: '700' }
            { name: 'AZURE_OPENAI_API_KEY', secretRef: 'openai-key' }
            { name: 'AZURE_OPENAI_ENDPOINT', value: openAiEndpoint }
            { name: 'AZURE_OPENAI_DEPLOYMENT', value: openAiDeployment }
            { name: 'AZURE_OPENAI_ROUTER_ENDPOINT', value: empty(openAiRouterEndpoint) ? openAiEndpoint : openAiRouterEndpoint }
            { name: 'AZURE_OPENAI_ROUTER_DEPLOYMENT', value: openAiRouterDeployment }
            { name: 'COMPANY_RAG_ENABLED', value: companyRagEnabled ? '1' : '0' }
            { name: 'WEB_SEARCH_COUNTRY', value: 'SA' }
            { name: 'WEB_SEARCH_CITY', value: 'Riyadh' }
            { name: 'WEB_SEARCH_REGION', value: 'Riyadh' }
            { name: 'WEB_SEARCH_TIMEZONE', value: 'Asia/Riyadh' }
          ], !empty(openAiRouterKey) ? [
            { name: 'AZURE_OPENAI_ROUTER_API_KEY', secretRef: 'openai-router-key' }
          ] : [], companyRagEnabled ? [
            { name: 'AZURE_SEARCH_ENDPOINT', value: searchEndpoint }
            { name: 'AZURE_SEARCH_INDEX', value: searchIndex }
            { name: 'AZURE_SEARCH_API_KEY', secretRef: 'search-key' }
            { name: 'AZURE_SEARCH_SEMANTIC_CONFIGURATION', value: 'turnb-semantic' }
            { name: 'AZURE_SEARCH_VECTOR_DIMENSIONS', value: '3072' }
            { name: 'AZURE_SEARCH_VECTOR_K', value: '50' }
            { name: 'COMPANY_RAG_TOP_K', value: '10' }
            { name: 'COMPANY_MAX_SUBQUERIES', value: '4' }
            { name: 'COMPANY_SEARCH_FILTER', value: 'status eq \'published\' and audience eq \'customer-facing\'' }
            { name: 'AZURE_OPENAI_EMBEDDING_DEPLOYMENT', value: embeddingDeployment }
          ] : [])
          probes: [
            {
              type: 'Liveness'
              httpGet: { path: '/health/live', port: 8000, scheme: 'HTTP' }
              initialDelaySeconds: 10
              periodSeconds: 30
            }
            {
              type: 'Readiness'
              httpGet: { path: '/health/ready', port: 8000, scheme: 'HTTP' }
              initialDelaySeconds: 10
              periodSeconds: 10
            }
          ]
        }
      ]
      scale: {
        minReplicas: 1
        maxReplicas: 1
      }
    }
  }
  dependsOn: [acrPull]
}

output applicationUrl string = 'https://${containerApp.properties.configuration.ingress.fqdn}'
output pullIdentityPrincipalId string = pullIdentity.properties.principalId
