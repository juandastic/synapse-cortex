# Ruta personal de OpenAI mediante CLIProxyAPI

Cortex conserva el contrato de Convex para web y móvil. Después de recuperar la
memoria, decide a dónde enviar la solicitud según el modelo y el ID de usuario
que Convex resolvió a partir de la sesión autenticada. El cliente de la app
nunca recibe claves del proxy ni tokens de ChatGPT.

## Configuración

En el equipo personal, usa una instancia dedicada de CLIProxyAPI con una sola
cuenta y Sign in with ChatGPT (SIWC) activo para Synapse. Verifica que la
autorización permita el uso del plan y que la cuenta tenga acceso a los
modelos de la app. Mantén la administración y los archivos OAuth locales.
Restringe el acceso por Tailscale al servidor de Cortex y exige una clave
independiente. La ruta privada debe aceptar únicamente
`POST /synapse/v1/chat/completions` y reenviar a
`/v1/chat/completions` con streaming, sin almacenamiento intermedio.
Usa un cliente identificado como Synapse. CLIProxyAPI puede seleccionar
otra credencial si identifica al cliente como Codex.

Configura las siguientes variables en el entorno de la API y recrea el servicio.

| Variable | Valor |
| --- | --- |
| `CLIPROXY_HOST` | IPv4 de Tailscale del equipo personal. Puerto fijo 8317. |
| `CLIPROXY_API_KEY` | Clave aleatoria de al menos 32 caracteres para el proxy. |
| `CLIPROXY_OWNER` | ID exacto de la fila de la cuenta en la tabla `users` de Convex. |
| `CLIPROXY_BACKGROUND` | Por defecto `false`. Actívala solo si la persona autoriza expresamente los resúmenes, la extracción y la compilación de memoria. |

Las credenciales OAuth quedan en el equipo personal. Consulta los
[términos de uso del plan](https://openai.com/policies/sign-in-with-chatgpt-terms/)
y la [guía de inferencia](https://developers.openai.com/siwc/token-sharing-open-source/models-and-inference).

## Operación

- Los turnos OpenAI del propietario usan el proxy. Otros usuarios y modelos conservan su proveedor. La transcripción y la consulta médica opcional siguen sus propias rutas.
- Los trabajos de memoria usan el usuario del contexto de la tarea. Los trabajos sin esa identidad conservan OpenRouter. El cambio no modifica los embeddings ni la base de datos.
- Si falla la conexión o el proxy devuelve HTTP 5xx antes de iniciar el flujo, se usa OpenRouter con su propia clave. Esto puede generar cargos. Los errores de autenticación, los límites HTTP 429 y los flujos interrumpidos se propagan sin cambiar de proveedor.
- Convex conserva el identificador del modelo y la asignación original del catálogo. Para confirmar la ruta efectiva, revisa el proveedor del evento de generación de Cortex o el registro `cliproxy.chat_completed`. Los fallos de conexión se registran como `CLIProxy unavailable`.
- Para desactivar esta ruta, elimina las cuatro variables y recrea el servicio. Conserva la clave de OpenRouter para las demás solicitudes y el respaldo.
