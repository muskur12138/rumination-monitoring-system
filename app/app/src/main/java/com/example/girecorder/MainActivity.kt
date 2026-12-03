package com.example.girecorder

import android.Manifest
import android.annotation.SuppressLint
import android.bluetooth.BluetoothDevice
import android.bluetooth.BluetoothGatt
import android.bluetooth.BluetoothGattCallback
import android.bluetooth.BluetoothGattCharacteristic
import android.bluetooth.BluetoothGattDescriptor
import android.bluetooth.BluetoothManager
import android.bluetooth.BluetoothProfile
import android.bluetooth.le.BluetoothLeScanner
import android.bluetooth.le.ScanCallback
import android.bluetooth.le.ScanResult
import android.bluetooth.le.ScanSettings
import android.content.Context
import android.content.pm.PackageManager
import android.os.Build
import android.os.Bundle
import androidx.activity.ComponentActivity
import androidx.activity.compose.setContent
import androidx.compose.foundation.ExperimentalFoundationApi
import androidx.compose.foundation.combinedClickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.items
import androidx.compose.material3.AlertDialog
import androidx.compose.material3.Button
import androidx.compose.material3.Card
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateMapOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.unit.dp
import androidx.core.app.ActivityCompat
import androidx.core.content.ContextCompat
import java.util.UUID







class MainActivity : ComponentActivity() {

    private fun requestPermissions() {
        val perms = mutableListOf<String>()
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.S) {
            perms.add(Manifest.permission.BLUETOOTH_SCAN)
            perms.add(Manifest.permission.BLUETOOTH_CONNECT)
        } else {
            perms.add(Manifest.permission.ACCESS_FINE_LOCATION)
        }
        val missing = perms.filter {
            ContextCompat.checkSelfPermission(this, it) != PackageManager.PERMISSION_GRANTED
        }
        if (missing.isNotEmpty()) {
            ActivityCompat.requestPermissions(this, missing.toTypedArray(), 1)
        }
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        requestPermissions()
        setContent {
            MaterialTheme {
                MonitorScreen()
            }
        }
    }
}


data class DeviceUi(
    val address: String,
    val name: String,
    val nickname: String? = null,
    val state: String = "未连接",
    val status: String = "",
    val connected: Boolean = false
)

@Composable
fun MonitorScreen() {
    val context = LocalContext.current
    val prefs = remember { context.getSharedPreferences("gimonitor", Context.MODE_PRIVATE) }

    val serviceUUID = UUID.fromString("12345678-1234-1234-1234-1234567890AB")
    val charUUID = UUID.fromString("ABCDEFAB-1234-5678-1234-ABCDEFABCDEF")
    val cccdUUID = UUID.fromString("00002902-0000-1000-8000-00805f9b34fb")

    val bluetoothManager =
        remember { context.getSystemService(Context.BLUETOOTH_SERVICE) as BluetoothManager }
    val adapter = remember { bluetoothManager.adapter }
    val scanner = remember { adapter.bluetoothLeScanner }


    val devices = remember { mutableStateMapOf<String, DeviceUi>() }

    val gatts = remember { mutableMapOf<String, BluetoothGatt>() }

    var scanning by remember { mutableStateOf(false) }
    var renaming by remember { mutableStateOf<String?>(null) }

    fun loadNickname(addr: String): String? = prefs.getString("nick_$addr", null)


    fun parseStatus(raw: String): String {
        return if (raw.startsWith("REC|")) {
            val parts = raw.split("|")
            if (parts.size >= 3) {
                val done = parts[1]
                val file = parts[2].replace("/", "")
                "录音中 · 已存 $done 个文件 · 当前 $file"
            } else raw
        } else if (raw.startsWith("ERR|")) {
            "异常：${raw.removePrefix("ERR|")}"
        } else raw
    }


    val gattCallback = remember {
        object : BluetoothGattCallback() {
            @SuppressLint("MissingPermission")
            override fun onConnectionStateChange(gatt: BluetoothGatt, status: Int, newState: Int) {
                val addr = gatt.device.address
                if (newState == BluetoothProfile.STATE_CONNECTED) {
                    gatt.discoverServices()
                    devices[addr]?.let { devices[addr] = it.copy(state = "已连接", connected = true) }
                } else if (newState == BluetoothProfile.STATE_DISCONNECTED) {
                    devices[addr]?.let { devices[addr] = it.copy(state = "已断开", connected = false, status = "") }
                    try { gatt.close() } catch (_: Exception) {}
                }
            }

            @SuppressLint("MissingPermission")
            override fun onServicesDiscovered(gatt: BluetoothGatt, status: Int) {
                if (status != BluetoothGatt.GATT_SUCCESS) return
                val addr = gatt.device.address
                val service = gatt.getService(serviceUUID) ?: return
                val char = service.getCharacteristic(charUUID) ?: return

                gatt.setCharacteristicNotification(char, true)
                char.getDescriptor(cccdUUID)?.let { desc ->
                    desc.value = BluetoothGattDescriptor.ENABLE_NOTIFICATION_VALUE
                    gatt.writeDescriptor(desc)
                }
                gatt.readCharacteristic(char)

                devices[addr]?.let { devices[addr] = it.copy(state = "已连接", connected = true) }
            }

            @SuppressLint("MissingPermission")
            override fun onCharacteristicChanged(
                gatt: BluetoothGatt,
                characteristic: BluetoothGattCharacteristic
            ) {
                val raw = characteristic.getStringValue(0) ?: return
                val addr = gatt.device.address
                devices[addr]?.let { devices[addr] = it.copy(status = parseStatus(raw)) }
            }

            @SuppressLint("MissingPermission")
            override fun onCharacteristicRead(
                gatt: BluetoothGatt,
                characteristic: BluetoothGattCharacteristic,
                status: Int
            ) {
                if (status != BluetoothGatt.GATT_SUCCESS) return
                val raw = characteristic.getStringValue(0) ?: return
                val addr = gatt.device.address
                devices[addr]?.let { devices[addr] = it.copy(status = parseStatus(raw)) }
            }
        }
    }


    val scanCallback = remember {
        object : ScanCallback() {
            override fun onScanResult(callbackType: Int, result: ScanResult) {
                val name = result.device.name ?: return
                if (!name.startsWith("GI-MONITOR")) return
                val addr = result.device.address
                if (!devices.containsKey(addr)) {
                    devices[addr] = DeviceUi(addr, name, loadNickname(addr))
                }
            }
        }
    }


    @SuppressLint("MissingPermission")
    fun connect(addr: String) {
        val d = devices[addr] ?: return
        devices[addr] = d.copy(state = "连接中…")
        val device = adapter.getRemoteDevice(addr)
        val gatt = device.connectGatt(context, false, gattCallback, BluetoothDevice.TRANSPORT_LE)
        gatts[addr] = gatt
    }

    @SuppressLint("MissingPermission")
    fun startScan() {
        scanning = true
        val settings = ScanSettings.Builder()
            .setScanMode(ScanSettings.SCAN_MODE_LOW_LATENCY)
            .build()
        scanner.startScan(null, settings, scanCallback)
    }

    @SuppressLint("MissingPermission")
    fun stopScan() {
        scanning = false
        try { scanner.stopScan(scanCallback) } catch (_: Exception) {}
    }


    Column(modifier = Modifier.fillMaxSize().padding(12.dp)) {
        Text("GI 监控（一对多）", style = MaterialTheme.typography.titleLarge)

        Row(
            modifier = Modifier.fillMaxWidth().padding(vertical = 8.dp),
            horizontalArrangement = Arrangement.spacedBy(8.dp)
        ) {
            Button(onClick = { if (scanning) stopScan() else startScan() }) {
                Text(if (scanning) "停止扫描" else "扫描设备")
            }
            Button(onClick = { devices.keys.toList().forEach { connect(it) } }) { Text("连接全部") }
            Button(onClick = {
                gatts.values.forEach { it.disconnect() }
                gatts.clear()
            }) { Text("断开全部") }
        }

        val list = devices.values.toList()
        val connected = list.count { it.connected }
        Text(
            "共 ${list.size} 台 · 已连接 $connected 台 · 长按设备设别名",
            style = MaterialTheme.typography.bodySmall
        )

        LazyColumn(modifier = Modifier.fillMaxSize()) {
            items(list, key = { it.address }) { d ->
                DeviceCard(
                    d = d,
                    onClick = {
                        if (d.connected) gatts[d.address]?.disconnect() else connect(d.address)
                    },
                    onLongClick = { renaming = d.address }
                )
            }
        }
    }


    renaming?.let { addr ->
        val d = devices[addr]
        if (d != null) {
            var text by remember(addr) { mutableStateOf(d.nickname ?: "") }
            AlertDialog(
                onDismissRequest = { renaming = null },
                title = { Text("设置别名") },
                text = {
                    Column {
                        Text("MAC: $addr", style = MaterialTheme.typography.bodySmall)
                        OutlinedTextField(
                            value = text,
                            onValueChange = { text = it },
                            singleLine = true,
                            label = { Text("如：1号机") }
                        )
                    }
                },
                confirmButton = {
                    TextButton(onClick = {
                        val nick = text.trim()
                        if (nick.isEmpty()) {
                            prefs.edit().remove("nick_$addr").apply()
                        } else {
                            prefs.edit().putString("nick_$addr", nick).apply()
                        }
                        devices[addr]?.let { devices[addr] = it.copy(nickname = nick.ifEmpty { null }) }
                        renaming = null
                    }) { Text("保存") }
                },
                dismissButton = {
                    TextButton(onClick = { renaming = null }) { Text("取消") }
                }
            )
        }
    }
}

@OptIn(ExperimentalFoundationApi::class)
@Composable
fun DeviceCard(
    d: DeviceUi,
    onClick: () -> Unit,
    onLongClick: () -> Unit
) {
    Card(
        modifier = Modifier
            .fillMaxWidth()
            .padding(vertical = 4.dp)
            .combinedClickable(onClick = onClick, onLongClick = onLongClick)
    ) {
        Column(modifier = Modifier.padding(12.dp)) {
            val display = d.nickname ?: d.name
            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.SpaceBetween
            ) {
                Text(display, style = MaterialTheme.typography.titleMedium)
                Text(
                    if (d.connected) "已连接" else d.state,
                    color = if (d.connected) Color(0xFF2E7D32) else Color.Gray
                )
            }
            Text(d.address, style = MaterialTheme.typography.bodySmall, color = Color.Gray)
            Text(
                if (d.connected) d.status else "—",
                style = MaterialTheme.typography.bodyMedium
            )
        }
    }
}
