# Hand Item Scanner — MediaPipe Hands + Gemini Vision (Print Automático)

Aplicativo em **Python + MediaPipe Hands + Gemini Vision (`google-genai`)** que rastreia suas mãos na webcam (com suporte automático ao **DroidCam**), tira um **print automático** quando você segura um item firme por ~1 segundo, identifica **exatamente o que é (lendo até o rótulo!) + quantidade** e anota tudo no **Bloco de Anotações** na tela.

## Configuração rápida (1 minuto)

1. Gere uma chave gratuita no Google AI Studio: https://aistudio.google.com/apikey
2. Abra o arquivo `.env` nesta pasta e cole sua chave:
   ```env
   GEMINI_API_KEY=sua_chave_aqui
   ```
3. Com o **DroidCam Client** conectado no PC, execute:
   ```powershell
   cd C:\Users\Thicon\.gemini\antigravity\scratch\hand-item-scanner
   .\.venv\Scripts\python.exe main.py
   ```

*(O app pula automaticamente telas pretas como o aviso do Iriun Webcam para abrir direto no DroidCam — e você também pode apertar `K` para alternar de câmera ao vivo!)*

## Atalhos

| Tecla | Ação |
|---|---|
| `ESPAÇO` | Tira um print agora e analisa com a Gemini API |
| `K` | Troca de câmera ao vivo (DroidCam / Webcam) |
| `M` | Alterna entre **Modo NA MÃO** e **Modo CENA TODA** |
| `T` | Liga/desliga o **Auto-Print** ao segurar firme |
| `H` | Mostra/oculta o esqueleto da mão |
| `Z` / `Backspace` | Desfaz a última anotação |
| `C` | Limpa o bloco de anotações |
| `S` | Salva a lista em `anotacoes.txt` |
| `Q` / `ESC` | Sair |
