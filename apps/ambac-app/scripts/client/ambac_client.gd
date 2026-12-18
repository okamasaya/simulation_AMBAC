class_name AmbacClient
extends Node
## The one place that talks to the AMBAC backend (contract: ambac-py spec/viewer_api.md).
##
## PC: starts `python -m ambac_py.server` as a child process and talks JSON-RPC 2.0
## over WebSocket. Phone (later): the same JSON goes to ambac-cpp's C ABI
## (ambac_call / ambac_set_notify / ambac_tick) through a GDExtension, and only
## this file changes. The rest of the app uses request() / call_async() / notify()
## and the `notified` signal only.

signal connected(hello: Dictionary)
signal notified(method: String, params: Dictionary)
signal failed(message: String)

const PROTOCOL := "0.1"

var url := ""
var server_pid := -1

var _ws := WebSocketPeer.new()
var _state := WebSocketPeer.STATE_CLOSED
var _next_id := 0
var _pending := {}          # id -> Callable(msg: Dictionary)
var _reader: Thread
var _mutex := Mutex.new()
var _ready_url := ""        # written by the reader thread
var _connecting := false


class _Waiter:
	signal done(msg: Dictionary)


## Python that has ambac_py installed: `-- --python <path>`, else $AMBAC_PYTHON,
## else "python" on Windows and "python3" elsewhere.
static func default_python() -> String:
	var args := OS.get_cmdline_user_args()
	var i := args.find("--python")
	if i >= 0 and i + 1 < args.size():
		return args[i + 1]
	var env := OS.get_environment("AMBAC_PYTHON")
	if env != "":
		return env
	return "python" if OS.get_name() == "Windows" else "python3"


## The backend bundled next to the exported app (Windows draft: backend/ambac-server.exe), or "".
## `--python` / $AMBAC_PYTHON still win, so a developer can use their own Python.
static func bundled_server() -> String:
	if OS.get_cmdline_user_args().has("--python") or OS.get_environment("AMBAC_PYTHON") != "":
		return ""
	var dir := OS.get_executable_path().get_base_dir()
	for name in ["ambac-server.exe", "ambac-server"]:
		var p := dir.path_join("backend").path_join(name)
		if FileAccess.file_exists(p):
			return p
	return ""


## Start the backend and connect when it prints its READY line.
func start_server(python: String = "") -> void:
	var exe := bundled_server() if python == "" else ""
	if python == "":
		python = default_python()
	var cmd := exe if exe != "" else python
	var args := PackedStringArray(["--host", "127.0.0.1", "--port", "0"])
	if exe == "":
		args = PackedStringArray(["-u", "-m", "ambac_py.server"]) + args
	var info := OS.execute_with_pipe(cmd, args)
	if info.is_empty():
		failed.emit("バックエンドを起動できません: %s" % (exe if exe != "" else python + " -m ambac_py.server"))
		return
	server_pid = info["pid"]
	_reader = Thread.new()
	_reader.start(_read_stdout.bind(info["stdio"] as FileAccess))


## Connect to a backend that is already running (e.g. ws://127.0.0.1:8765).
func connect_to(ws_url: String) -> void:
	_mutex.lock()
	_ready_url = ws_url
	_mutex.unlock()


func _read_stdout(pipe: FileAccess) -> void:
	# Runs on its own thread: wait for "AMBAC_SERVER_READY ws://...", then keep
	# draining stdout so the backend never blocks on a full pipe.
	while pipe.is_open() and pipe.get_error() == OK:
		var line := pipe.get_line()
		if line.begins_with("AMBAC_SERVER_READY"):
			_mutex.lock()
			_ready_url = line.split(" ")[1].strip_edges()
			_mutex.unlock()
		elif line != "":
			print("[ambac] ", line)


func _process(_delta: float) -> void:
	if not _connecting and _state == WebSocketPeer.STATE_CLOSED:
		_mutex.lock()
		var u := _ready_url
		_mutex.unlock()
		if u != "" and u != url:
			url = u
			_ws.inbound_buffer_size = 1 << 26   # pose.from_video sends every frame with a thumbnail
			_ws.outbound_buffer_size = 1 << 20
			var err := _ws.connect_to_url(url)
			if err != OK:
				failed.emit("接続できません: %s" % url)
				return
			_connecting = true
	_ws.poll()
	var st := _ws.get_ready_state()
	if st == WebSocketPeer.STATE_OPEN and _state != WebSocketPeer.STATE_OPEN:
		_state = st
		_connecting = false
		request("server.hello", {"client": "ambac-app", "client_version": "0.1.0", "protocol": PROTOCOL},
			func(msg: Dictionary) -> void:
				if msg.has("error"):
					failed.emit(str(msg["error"]))
				else:
					connected.emit(msg["result"]))
	elif st == WebSocketPeer.STATE_CLOSED and _state == WebSocketPeer.STATE_OPEN:
		_state = st
		failed.emit("バックエンドとの接続が切れました")
	while _ws.get_available_packet_count() > 0:
		var text := _ws.get_packet().get_string_from_utf8()
		var msg = JSON.parse_string(text)
		if typeof(msg) != TYPE_DICTIONARY:
			continue
		if msg.has("id") and msg["id"] != null:
			var id := int(msg["id"])
			if _pending.has(id):
				var cb: Callable = _pending[id]
				_pending.erase(id)
				if cb.is_valid():
					cb.call(msg)
		elif msg.has("method"):
			notified.emit(msg["method"], msg.get("params", {}))


func is_open() -> bool:
	return _state == WebSocketPeer.STATE_OPEN


## Send a request; `on_reply` gets the whole reply ({"result": ...} or {"error": ...}).
func request(method: String, params: Dictionary = {}, on_reply: Callable = Callable()) -> int:
	_next_id += 1
	_pending[_next_id] = on_reply
	_ws.send_text(JSON.stringify({"jsonrpc": "2.0", "id": _next_id, "method": method, "params": params}))
	return _next_id


## `var reply = await client.call_async("model.load", {...})`
func call_async(method: String, params: Dictionary = {}) -> Dictionary:
	var w := _Waiter.new()
	request(method, params, func(msg: Dictionary) -> void: w.done.emit(msg))
	return await w.done


## Fire and forget (no reply; errors come back as a `log` notification).
func notify(method: String, params: Dictionary = {}) -> void:
	if is_open():
		_ws.send_text(JSON.stringify({"jsonrpc": "2.0", "method": method, "params": params}))


func shutdown() -> void:
	if is_open():
		_ws.send_text(JSON.stringify({"jsonrpc": "2.0", "id": 0, "method": "server.shutdown", "params": {}}))
		_ws.poll()
	if server_pid > 0 and OS.is_process_running(server_pid):
		OS.delay_msec(200)
		if OS.is_process_running(server_pid):
			OS.kill(server_pid)
	server_pid = -1


func _exit_tree() -> void:
	shutdown()
	if _reader and _reader.is_started():
		_reader.wait_to_finish()
