const cache_name = "hyperdrone-custom-glb-v1";

export function check_glb(bytes){
    const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
    if(bytes.length < 20 || view.getUint32(0, true) !== 0x46546c67 || view.getUint32(4, true) !== 2 || view.getUint32(8, true) !== bytes.length || view.getUint32(16, true) !== 0x4e4f534a){
        throw new Error("Choose a binary glTF 2.0 (.glb) scene.");
    }
    const json_size = view.getUint32(12, true);
    if(!json_size || json_size % 4 !== 0 || json_size > bytes.length - 20){
        throw new Error("The GLB has an invalid JSON chunk length.");
    }
}

function cache_key(hash){
    return new URL(`./custom-scenes/${hash}`, import.meta.url);
}

export async function save_glb(file){
    const bytes = new Uint8Array(await file.arrayBuffer());
    check_glb(bytes);
    const digest = new Uint8Array(await crypto.subtle.digest("SHA-256", bytes));
    const hash = Array.from(digest, byte => byte.toString(16).padStart(2, "0")).join("");
    const cache = await caches.open(cache_name);
    await cache.put(cache_key(hash), new Response(file, {headers: {"X-Filename": encodeURIComponent(file.name)}}));
    return `local:${hash}`;
}

export async function saved_glbs(){
    const cache = await caches.open(cache_name);
    const keys = await cache.keys();
    return Promise.all(keys.map(async key => {
        const hash = new URL(key.url).pathname.split("/").pop();
        const response = await cache.match(key);
        return {name: `local:${hash}`, label: decodeURIComponent(response.headers.get("X-Filename"))};
    }));
}

export async function load_saved_glb(name){
    const cache = await caches.open(cache_name);
    const response = await cache.match(cache_key(name.slice("local:".length)));
    if(!response){
        throw new Error("This scene is missing from the browser cache. Choose the .glb file again.");
    }
    return new Uint8Array(await response.arrayBuffer());
}
