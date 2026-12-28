#!/bin/sh
# Pone la misma versión en todos los archivos de demo/, para que el navegador no mezcle copias viejas y nuevas.
# Correr antes de publicar un cambio: scripts/version_demo.sh
cd "$(dirname "$0")/../demo" || exit 1
quitar='s/\?v=[0-9a-f]+"/"/g; s/(name="version" content=")[0-9a-f]*/\1/; s/(const VERSION = ")[0-9a-f]*/\1/'
sed -E -i "$quitar" index.html app.js sesion.js trabajador.js
v=$(cat index.html estilo.css ../estilo/base.css ../estilo/vivo.js ./*.js datos.json motor.wasm | sha256sum | cut -c1-8)
sed -E -i "s/(name=\"version\" content=\")/\1$v/; s/(href|src)=\"((estilo|app|escena|sesion|musica|teclado-audio|\.\.\/estilo\/base|\.\.\/estilo\/vivo)\.(js|css))\"/\1=\"\2?v=$v\"/" index.html
sed -E -i "s/(const VERSION = \")/\1$v/; s/\"(\.\/[a-z-]+\.(js|json|wasm))\"/\"\1?v=$v\"/g" app.js sesion.js trabajador.js
echo "$v"
