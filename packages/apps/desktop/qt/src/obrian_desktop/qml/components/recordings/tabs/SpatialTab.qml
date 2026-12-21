import QtQuick
import QtQuick.Layouts
import "../.."

// Spatial tab — head-coordinate sensor layout canvas.
Card {
    Layout.fillWidth: true
    Layout.fillHeight: true

    ColumnLayout {
        anchors.fill: parent
        anchors.margins: 16
        spacing: 10
        Text {
            Layout.fillWidth: true
            visible: !recordingsSpatial.spatialAvailable
            text: "No spatial metadata — this recording has no channel position information, so a sensor layout cannot be shown. Positions come from the file header (e.g. MNE .fif/.vhdr electrode coils) or a .json sidecar 'channel_positions' key."
            color: theme.text_secondary
            font.pixelSize: 13
            wrapMode: Text.WordWrap
        }
        Item {
            Layout.fillWidth: true
            Layout.fillHeight: true
            visible: recordingsSpatial.spatialAvailable
            Rectangle {
                anchors.fill: parent
                radius: 8
                color: theme.bg
                border.color: theme.line
                Canvas {
                    id: topoCanvas
                    anchors.fill: parent
                    anchors.margins: 10
                    onPaint: {
                        var ctx = getContext("2d")
                        ctx.reset()
                        var pts = recordingsSpatial.spatialPoints
                        if (!pts || pts.length === 0) {
                            ctx.fillStyle = theme.text_muted
                            ctx.font = "12px sans-serif"
                            ctx.fillText("Position data present but empty after filtering.", 16, 26)
                            return
                        }
                        // positions carry their channel name — labels stay
                        // aligned even when some channels lack real coordinates
                        // (all-zero points are dropped by the controller).
                        var w = width, h = height
                        var minX = Infinity, maxX = -Infinity, minY = Infinity, maxY = -Infinity
                        for (var i = 0; i < pts.length; i++) {
                            if (pts[i].x < minX) minX = pts[i].x
                            if (pts[i].x > maxX) maxX = pts[i].x
                            if (pts[i].y < minY) minY = pts[i].y
                            if (pts[i].y > maxY) maxY = pts[i].y
                        }
                        var pad = 30
                        var spanX = Math.max(1e-9, maxX - minX)
                        var spanY = Math.max(1e-9, maxY - minY)
                        var scale = Math.min((w - pad * 2) / spanX, (h - pad * 2) / spanY)
                        var ox = (w - spanX * scale) / 2
                        var oy = (h - spanY * scale) / 2
                        function px(p) { return ox + (p.x - minX) * scale }
                        function py(p) { return h - (oy + (p.y - minY) * scale) } // y-up → screen
                        // faint head outline (reference circle, not data)
                        var cx = ox + spanX * scale / 2
                        var cy = oy + spanY * scale / 2
                        var headR = Math.min(spanX, spanY) * scale * 0.52
                        ctx.strokeStyle = theme.line
                        ctx.lineWidth = 1
                        ctx.beginPath()
                        ctx.arc(cx, cy, headR, 0, Math.PI * 2)
                        ctx.stroke()
                        ctx.fillStyle = theme.accent
                        var labelled = pts.length <= 60
                        for (var j = 0; j < pts.length; j++) {
                            var x = px(pts[j]), y = py(pts[j])
                            ctx.beginPath()
                            ctx.arc(x, y, 3.5, 0, Math.PI * 2)
                            ctx.fill()
                            if (labelled) {
                                var nm = pts[j].name || ""
                                if (nm.length > 8) nm = nm.substring(0, 7) + "…"
                                ctx.fillStyle = theme.text_muted
                                ctx.font = "9px sans-serif"
                                ctx.fillText(nm, x + 5, y + 3)
                                ctx.fillStyle = theme.accent
                            }
                        }
                        ctx.fillStyle = theme.text_muted
                        ctx.font = "10px sans-serif"
                        ctx.fillText("x–y head-coordinate projection (z ignored) · metres", 10, h - 8)
                    }
                    Connections {
                        target: recordingsSpatial
                        function onSpatialChanged() { topoCanvas.requestPaint() }
                    }
                }
            }
        }
    }
}
