import {Conta} from "../../conta.js";
import {create_touch_stick} from "../../touch-stick.js";

const API_VERSION = 1;
const DEFAULT_SCENE = "ProcTHOR-Train-1";
const ROBOT_VIEW_WIDTH = 80; // the on-policy trainer's camera: the bundle renders 4x and the robot view box-filters back
const SUCCESS_DISTANCE = 0.10; // m
const SUCCESS_YAW = 5 * Math.PI / 180;
const SUCCESS_HOLD = 0.5; // s of simulated time
const COUNTDOWN_MS = 1000;
const RESULT_MS = 1800;
const PRECISION = 0.25;
const DEADZONE = 0.1;

const params = new URLSearchParams(window.location.search);
const requested_frames = Number.parseInt(params.get("frames") || "0", 10);
const max_frames = Number.isFinite(requested_frames) && requested_frames > 0 ? requested_frames : 0;
const conta = new Conta();

const status_element = document.getElementById("status");
const error_element = document.getElementById("error");
const progress_element = document.getElementById("progress");
const scene_select = document.getElementById("scene");
const max_position = document.getElementById("max-position");
const max_position_value = document.getElementById("max-position-value");
const max_yaw = document.getElementById("max-yaw");
const max_yaw_value = document.getElementById("max-yaw-value");
const overlay = document.getElementById("overlay");
const robot_view = document.getElementById("robot-view");
const assist = document.getElementById("assist");
const next_round = document.getElementById("next-round");
const views = document.getElementById("views");
const live_canvas = document.getElementById("live");
const target_canvas = document.getElementById("target");
const target_overlay_canvas = document.getElementById("target-overlay");
const banner = document.getElementById("banner");
const round_time = document.getElementById("round-time");
const best_time = document.getElementById("best-time");
const assist_readout = document.getElementById("assist-readout");

const keys = new Set();
const images = new Map();
let module = null;
// loading -> countdown -> flying -> over -> countdown ...; "frames" for ?frames=N runs, "failed" after an error
let phase = "loading";
let phase_end = 0;
let reset_requested = false;
let hold = 0;
let last_seconds = 0;
let last_frame = null;
let last_pose = null;

const left_stick = create_touch_stick(document.getElementById("left-stick"), () => phase === "flying");
const right_stick = create_touch_stick(document.getElementById("right-stick"), () => phase === "flying");
document.body.classList.toggle("touch-ui", navigator.maxTouchPoints > 0);

function set_status(text){
    status_element.textContent = text;
}

function show_banner(text){
    banner.textContent = text;
    banner.hidden = !text;
}

function enter(next){
    phase = next;
    phase_end = performance.now() + (next === "countdown" ? COUNTDOWN_MS : next === "over" ? RESULT_MS : 0);
    if(next === "countdown"){
        show_banner("Get ready");
    }
    if(next === "flying"){
        show_banner("");
    }
}

function start_round(){
    reset_requested = true;
    hold = 0;
    last_seconds = 0;
    enter("countdown");
}

function finish(message){
    show_banner(message);
    enter("over");
}

function best_key(){
    return `hyperdrone.target_frame.best.${max_position.value}.${max_yaw.value}`;
}

function read_best(){
    try{
        const value = Number(localStorage.getItem(best_key()));
        return value > 0 ? value : null;
    }
    catch{
        return null;
    }
}

function write_best(seconds){
    try{
        localStorage.setItem(best_key(), String(seconds));
    }
    catch{
    }
}

function show_best(){
    const best = read_best();
    best_time.textContent = best === null ? "" : `Best ${best.toFixed(1)} s at this difficulty`;
}

function update_difficulty(){
    max_position_value.textContent = `${Number(max_position.value).toFixed(2)} m`;
    max_yaw_value.textContent = `${max_yaw.value}°`;
    show_best();
}

function axis(value){
    const magnitude = Math.abs(value);
    return magnitude < DEADZONE ? 0 : Math.sign(value) * (magnitude - DEADZONE) / (1 - DEADZONE);
}

function key(code){
    return Number(keys.has(code));
}

// [linear_velocity (3), yaw_rate] in the level body frame (FLU, normalized to [-1, 1]), then next_round, active and the difficulty (max offset in m, max yaw in rad)
function poll_input(){
    const now = performance.now();
    if(phase === "countdown" && now >= phase_end){
        enter("flying");
    }
    if(phase === "over" && now >= phase_end){
        start_round();
    }
    const flying = phase === "flying" && !document.hidden;
    const command = [0, 0, 0, 0];
    if(flying){
        const scale = keys.has("ShiftLeft") || keys.has("ShiftRight") ? PRECISION : 1;
        command[0] += scale * (key("KeyW") - key("KeyS"));
        command[1] += scale * (key("KeyA") - key("KeyD"));
        command[2] += scale * (key("KeyE") - key("KeyQ"));
        command[3] += scale * (key("ArrowLeft") - key("ArrowRight"));
        const gamepad = [...(navigator.getGamepads?.() || [])].find(pad => pad && pad.connected && pad.axes.length >= 4);
        if(gamepad){
            command[3] -= axis(gamepad.axes[0]);
            command[2] -= axis(gamepad.axes[1]);
            command[1] -= axis(gamepad.axes[2]);
            command[0] -= axis(gamepad.axes[3]);
        }
        command[3] -= left_stick.x;
        command[2] -= left_stick.y;
        command[1] -= right_stick.x;
        command[0] -= right_stick.y;
    }
    const input = [...command.map(value => Math.max(-1, Math.min(1, value))), Number(reset_requested), Number(flying), Number(max_position.value), Number(max_yaw.value) * Math.PI / 180];
    reset_requested = false;
    return input;
}

// box-filters factor x factor blocks of the HWC float observation channels [offset, offset + 3) into the canvas
function paint(canvas, values, width, height, channels, offset, factor){
    const image_width = width / factor;
    const image_height = height / factor;
    if(canvas.width !== image_width || canvas.height !== image_height){
        canvas.width = image_width;
        canvas.height = image_height;
    }
    const context = canvas.getContext("2d");
    let image = images.get(canvas);
    if(!image || image.width !== image_width || image.height !== image_height){
        image = context.createImageData(image_width, image_height);
        images.set(canvas, image);
    }
    const data = image.data;
    const scale = 255 / (factor * factor);
    for(let y = 0; y < image_height; y++){
        for(let x = 0; x < image_width; x++){
            let red = 0, green = 0, blue = 0;
            for(let dy = 0; dy < factor; dy++){
                let index = ((y * factor + dy) * width + x * factor) * channels + offset;
                for(let dx = 0; dx < factor; dx++, index += channels){
                    red += values[index];
                    green += values[index + 1];
                    blue += values[index + 2];
                }
            }
            const pixel = (y * image_width + x) * 4;
            data[pixel] = red * scale;
            data[pixel + 1] = green * scale;
            data[pixel + 2] = blue * scale;
            data[pixel + 3] = 255;
        }
    }
    context.putImageData(image, 0, 0);
}

function update_assist(target_x, target_y, target_z, yaw_error){
    assist_readout.hidden = !assist.checked;
    if(!assist.checked){
        return;
    }
    const offset = (value, positive, negative) => `${value >= 0 ? positive : negative} ${Math.abs(value).toFixed(2)} m`;
    const degrees = yaw_error * 180 / Math.PI;
    assist_readout.textContent = `Target ${offset(target_x, "ahead", "behind")} · ${offset(target_y, "left", "right")} · ${offset(target_z, "up", "down")} · turn ${degrees >= 0 ? "left" : "right"} ${Math.abs(degrees).toFixed(0)}°`;
}

function ready(){
    scene_select.disabled = false;
    next_round.disabled = false;
    progress_element.hidden = true;
    if(max_frames > 0){
        phase = "frames";
        return;
    }
    set_status("Fly to the pose the target frame was taken from and hold it");
    enter("countdown");
}

// the observation buffer stays valid until the next frame, so display toggles repaint it while the simulation holds
function draw(){
    views.classList.toggle("overlay", overlay.checked);
    views.classList.toggle("robot", robot_view.checked);
    if(last_frame === null){
        return;
    }
    const {pointer, width, height, channels} = last_frame;
    const heap = module.HEAPU8;
    const values = new Float32Array(heap.buffer, heap.byteOffset + pointer, width * height * channels);
    const factor = robot_view.checked ? width / ROBOT_VIEW_WIDTH : 1;
    paint(live_canvas, values, width, height, channels, 0, factor);
    paint(overlay.checked ? target_overlay_canvas : target_canvas, values, width, height, channels, 3, factor);
}

// the observation is HWC with channels [current frame (3) | target frame (3)]; the target offset is in the level body frame (FLU, m) and the yaw error is the turn to the target heading (rad, positive left)
function on_frame(pointer, width, height, channels, target_x, target_y, target_z, yaw_error, seconds, terminated, truncated){
    last_frame = {pointer, width, height, channels};
    last_pose = [target_x, target_y, target_z, yaw_error];
    draw();
    if(phase === "loading"){
        ready();
    }
    round_time.textContent = `${seconds.toFixed(1)} s`;
    update_assist(target_x, target_y, target_z, yaw_error);
    if(phase !== "flying"){
        return;
    }
    if(terminated){
        finish("Out of bounds: you left the clear space around the target");
        return;
    }
    if(truncated){
        finish("Time's up");
        return;
    }
    const matched = Math.hypot(target_x, target_y, target_z) < SUCCESS_DISTANCE && Math.abs(yaw_error) < SUCCESS_YAW;
    hold = matched ? hold + seconds - last_seconds : 0;
    last_seconds = seconds;
    if(hold >= SUCCESS_HOLD){
        const best = read_best();
        if(best === null || seconds < best){
            write_best(seconds);
        }
        show_best();
        finish(`Matched in ${seconds.toFixed(1)} s`);
    }
}

function show_error(error, message){
    console.error(error);
    phase = "failed";
    error_element.textContent = message || String(error?.message || error);
    error_element.hidden = false;
    set_status("Unavailable");
}

async function fetch_asset(asset){
    progress_element.hidden = false;
    const bytes = await conta.load(asset.reference, {
        on_progress: ({phase: step, received, total}) => {
            if(step !== "download"){
                set_status(`${step === "cache" ? "Loading cached" : step === "verify" ? "Verifying" : "Locating"} ${asset.name}…`);
                progress_element.removeAttribute("value");
                return;
            }
            set_status(`Downloading ${asset.name}: ${(received / 1024 / 1024).toFixed(1)}${total ? ` / ${(total / 1024 / 1024).toFixed(1)}` : ""} MB`);
            if(total){
                progress_element.value = Math.min(100, Math.floor(received / total * 100));
                progress_element.max = 100;
            }
            else{
                progress_element.removeAttribute("value");
            }
        },
    });
    return bytes;
}

document.addEventListener("keydown", event => {
    if(event.target instanceof HTMLInputElement && event.target.type !== "checkbox" && event.target.type !== "range" || event.target instanceof HTMLSelectElement){
        return;
    }
    if(event.code === "KeyN" && !event.repeat && !next_round.disabled){
        start_round();
        return;
    }
    if(["KeyW", "KeyA", "KeyS", "KeyD", "KeyE", "KeyQ", "ArrowLeft", "ArrowRight", "ShiftLeft", "ShiftRight"].includes(event.code)){
        event.preventDefault();
        keys.add(event.code);
    }
});
document.addEventListener("keyup", event => keys.delete(event.code));
window.addEventListener("blur", () => {
    keys.clear();
    left_stick.clear();
    right_stick.clear();
});
next_round.addEventListener("click", () => {
    next_round.blur();
    start_round();
});
max_position.addEventListener("input", update_difficulty);
max_yaw.addEventListener("input", update_difficulty);
overlay.addEventListener("change", draw);
robot_view.addEventListener("change", draw);
assist.addEventListener("change", () => {
    if(last_pose !== null){
        update_assist(...last_pose);
    }
});
scene_select.addEventListener("change", () => {
    const next = new URLSearchParams(window.location.search);
    next.set("scene", scene_select.value);
    window.location.search = next.toString();
});
update_difficulty();

async function main(){
    if(!window.isSecureContext){
        throw new Error("Open this page over HTTPS or localhost to enable WebGPU.");
    }
    if(!navigator.gpu){
        throw new Error("WebGPU is unavailable in this browser. Open the page in a browser with WebGPU support enabled.");
    }
    set_status("Loading the simulation…");
    const {default: createModule} = await import("../../blob/tasks/target_frame/target_frame_web.js");
    module = await createModule({
        print: text => console.log(text),
        printErr: text => console.error(text),
        onAbort: reason => show_error(reason, reason === "annotations::free_space: no valid positions found"
            ? `Could not find clear target poses in ${scene_select.value || "this scene"}. Choose another scene.`
            : `Simulation stopped: ${reason || "an unexpected error occurred"}`),
        rlt_status: text => {
            if(phase === "loading" || phase === "frames"){
                set_status(text);
            }
        },
        rlt_input: poll_input,
        rlt_frame: on_frame,
    });
    if(module._target_frame_api_version?.() !== API_VERSION){
        throw new Error("The page and simulation bundle are incompatible. Deploy the matching blob/tasks/target_frame files and update the pinned revision in download_blob.sh.");
    }
    const scenes = JSON.parse(module.ccall("target_frame_scenes", "string", [], []));
    const scene = scenes.find(entry => entry.name === (params.get("scene") || DEFAULT_SCENE));
    if(!scene){
        throw new Error(`Unknown scene: ${params.get("scene")}`);
    }
    for(const entry of scenes){
        scene_select.add(new Option(entry.name, entry.name, entry === scene, entry === scene));
    }
    module.FS.writeFile("/scene.glb", await fetch_asset(scene));
    const seed = Number.parseInt(params.get("seed") || "", 10);
    set_status("Preparing the scene…");
    const result = await module.ccall("target_frame_run", "number", ["string", "number", "number"], ["/scene.glb", max_frames, Number.isFinite(seed) ? seed : crypto.getRandomValues(new Uint32Array(1))[0]], {async: true});
    if(result !== 0){
        throw new Error(`The simulation exited with status ${result}.`);
    }
    if(max_frames > 0){
        set_status(`Rendered ${max_frames} frames`);
    }
}

main().catch(show_error);
