# ALERT HUNTER 2.0

Bot de alertas basado en las estrategias **F_RUPTURA_55** y **G_RSI2_TENDENCIA** con filtro de régimen (`SPY` y `BTC-EUR` frente a `SMA200`), evaluación histórica por activo y acción recomendada (`COMPRA`, `VENTA (REVISAR / REDUCIR)`, `MANTENER`, `ESPERAR`).

## Configuración en GitHub

1. Asegúrate de que el script principal esté en la raíz con el nombre `alert_hunter_v2.py`.
2. Ve a **Settings > Secrets and variables > Actions** y añade:
   - `TELEGRAM_BOT_TOKEN`: token de tu bot de Telegram.
   - `TELEGRAM_CHAT_ID`: ID del chat o canal destino.
3. Ve a **Settings > Actions > General > Workflow permissions** y selecciona **Read and write permissions**.

> Aviso: herramienta de apoyo basada en datos históricos; no es asesoramiento financiero ni garantiza resultados.
