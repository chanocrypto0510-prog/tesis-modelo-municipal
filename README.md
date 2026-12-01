# Modelo municipal 2020–2025

Sistema de apoyo para la tesis «Modelo de programación lineal para optimizar la distribución y ejecución de los recursos públicos en municipalidades del Perú, 2026».

## Publicar en Streamlit Community Cloud

1. Crear un repositorio en GitHub, por ejemplo `tesis-modelo-municipal`.
2. Subir **el contenido de esta carpeta**, conservando las carpetas `data`, `assets` y `.streamlit`. No subir el ZIP como archivo único. No subir `.deps`, logs ni credenciales.
3. Entrar en https://share.streamlit.io/ y conectar la cuenta de GitHub.
4. Crear una aplicación y seleccionar el repositorio, su rama (habitualmente `main`) y el archivo principal `app.py`.
5. En las opciones avanzadas seleccionar **Python 3.12**. No se necesitan secretos para esta versión.
6. Publicar y verificar Inicio, fichas, métricas y resultados. Probar también el caso Huanchaco, 2021, La Libertad, Trujillo.
7. Compartir el enlace HTTPS que entregue Streamlit. La PC original puede permanecer apagada.

La configuración está preparada para Community Cloud; las versiones de dependencias son las del entorno local verificado. La instalación en el servidor remoto debe completarse antes de dar por validada la publicación.

Documentación oficial: https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/deploy

## Ejecutar en otra computadora

Instalar Python 3.12. Abrir una terminal en esta carpeta y ejecutar:

```sh
python -m venv .venv
```

Windows:
```powershell
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python -m streamlit run app.py
```

Linux o macOS:
```sh
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m streamlit run app.py
```

## Archivos incluidos

- `app.py`: interfaz y análisis.
- `caso_optimizado.py`: explicación del caso y gráfico tridimensional.
- `data/`: seis CSV empleados por la aplicación.
- `assets/`: imagen de portada.
- `requirements.txt`: dependencias.
- `.streamlit/config.toml`: apariencia y configuración.
- `MANIFIESTO_DATOS.json`: tamaños y huellas de los CSV para comprobar integridad.

## Datos y alcance

La aplicación incluye 11 295 registros de municipalidad-año, 2020–2025, e información presupuestal e institucional agregada empleada en la tesis, procedente de MEF y RENAMU. Los CSV se conservan sin modificar respecto del software local. No contiene cuentas de Centix ni sus datos de abonados.

Esta es una aplicación de consulta: presenta resultados precalculados del modelo y permite explorar casos. No incluye el proceso original de extracción y optimización de toda la investigación. Los montos propuestos representan escenarios potenciales, no gasto ejecutado ni ahorros disponibles sin autorización.

La versión preparada no tiene autenticación propia. Si se publica con acceso público, los visitantes podrán consultar la información mostrada; un repositorio público también permite descargar los CSV. Elegir la visibilidad del repositorio y de la aplicación al publicar.
