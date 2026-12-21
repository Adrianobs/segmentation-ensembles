$ContainerName = "segmentacao_semantica"

# 1. Garante que o container esteja rodando (inicia em <1s se estiver parado)
$running = docker inspect -f '{{.State.Running}}' $ContainerName 2>$null
if ($running -ne "true") {
    docker start $ContainerName > $null
}

# 2. Executa o Python diretamente dentro do seu container já configurado
docker exec -w /workspace -e "HF_TOKEN=$env:HF_TOKEN" $ContainerName python @args