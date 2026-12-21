import QtQuick
import QtQuick.Layouts

// Interactive signal canvas — stacked decimated traces, event markers,
// drag pan + wheel zoom. Reads studioCtl.viewer* properties.
Rectangle {
    id: box
    visible: studioCtl.viewerAvailable
    Layout.fillWidth: true
    implicitHeight: 260
    radius: 8
    color: theme.bg
    border.color: theme.line
    clip: true

    property real _panStart: 0
    property real _offsetStart: 0

    // Channel toggle strip — hidden until a window reports channel names.
    Flickable {
        id: chipStrip
        anchors.left: parent.left
        anchors.right: parent.right
        anchors.top: parent.top
        height: 26
        visible: (studioCtl.viewerInfo.all_names || []).length > 1
        contentWidth: chipsRow.width
        clip: true
        interactive: contentWidth > width

        Row {
            id: chipsRow
            height: 26
            spacing: 4
            Repeater {
                model: studioCtl.viewerInfo.all_names || []
                delegate: Rectangle {
                    required property var modelData
                    height: 20
                    width: Math.min(110, chipText.implicitWidth + 14)
                    radius: 10
                    color: (studioCtl.viewerInfo.names || []).indexOf(modelData) >= 0
                           ? theme.accent : theme.surface_alt
                    border.color: theme.border
                    Text {
                        id: chipText
                        anchors.centerIn: parent
                        text: modelData
                        color: (studioCtl.viewerInfo.names || []).indexOf(modelData) >= 0
                               ? theme.on_accent : theme.text_secondary
                        font.pixelSize: 10
                    }
                    MouseArea {
                        anchors.fill: parent
                        cursorShape: Qt.PointingHandCursor
                        onClicked: studioCtl.viewerToggleChannel(modelData)
                    }
                }
            }
        }
    }

    Canvas {
        id: sigCanvas
        anchors.left: parent.left
        anchors.right: parent.right
        anchors.top: chipStrip.visible ? chipStrip.bottom : parent.top
        anchors.bottom: parent.bottom
        anchors.margins: 6
        onPaint: pageSig.paint()
    }

    QtObject {
        id: pageSig
        function paint() {
            var ctx = sigCanvas.getContext("2d")
            ctx.reset()
            var info = studioCtl.viewerInfo
            var rows = info.rows || 0
            var cols = info.cols || 0
            var data = studioCtl.viewerData
            var names = info.names || []
            var w = sigCanvas.width, h = sigCanvas.height
            if (info.loading) {
                _msg(ctx, w, h, "Loading window…")
                return
            }
            if (info.error) {
                _msg(ctx, w, h, info.error)
                return
            }
            if (!rows || !cols || !data.length) {
                _msg(ctx, w, h, "No data in this window.")
                return
            }
            var gutter = 74
            var axisH = 18
            var pad = 6
            var plotX = gutter
            var plotW = Math.max(10, w - gutter - pad)
            var plotH = Math.max(10, h - pad * 2 - axisH)
            var laneH = plotH / rows
            var t0 = info.t0 || 0
            var t1 = info.t1 || t0 + 1
            var span = Math.max(1e-9, t1 - t0)

            // lane separators + channel labels
            ctx.font = "10px sans-serif"
            for (var r = 0; r <= rows; r++) {
                var ySep = pad + laneH * r
                ctx.strokeStyle = theme.line
                ctx.lineWidth = 1
                ctx.beginPath()
                ctx.moveTo(plotX, ySep)
                ctx.lineTo(plotX + plotW, ySep)
                ctx.stroke()
            }
            for (var r2 = 0; r2 < rows; r2++) {
                var nm = r2 < names.length ? names[r2] : "CH" + (r2 + 1)
                if (nm.length > 11) nm = nm.substring(0, 10) + "…"
                ctx.fillStyle = theme.text_muted
                ctx.fillText(nm, pad, pad + laneH * r2 + laneH / 2 + 3)
            }

            // traces — per-lane autoscale
            ctx.strokeStyle = theme.accent
            ctx.lineWidth = 1
            for (var r3 = 0; r3 < rows; r3++) {
                var base = r3 * cols
                var mid = pad + laneH * r3 + laneH / 2
                var mn = Infinity, mx = -Infinity
                for (var t = 0; t < cols; t++) {
                    var v = data[base + t]
                    if (v < mn) mn = v
                    if (v > mx) mx = v
                }
                var half = Math.max((mx - mn) / 2, 1e-9) * 0.92
                var centre = (mx + mn) / 2
                ctx.beginPath()
                for (var t2 = 0; t2 < cols; t2++) {
                    var v2 = data[base + t2]
                    var x = plotX + (t2 / (cols - 1)) * plotW
                    var y = mid - ((v2 - centre) / half) * (laneH / 2 - 2)
                    if (t2 === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y)
                }
                ctx.stroke()
            }

            // event markers
            var evs = studioCtl.viewerEvents || []
            for (var e = 0; e < evs.length; e++) {
                var tev = evs[e].t
                if (tev < t0 || tev > t1) continue
                var xe = plotX + ((tev - t0) / span) * plotW
                ctx.strokeStyle = "rgba(232,163,61,0.8)"
                ctx.lineWidth = 1
                ctx.beginPath()
                ctx.moveTo(xe, pad)
                ctx.lineTo(xe, pad + plotH)
                ctx.stroke()
                var lbl = String(evs[e].label || "")
                if (lbl) {
                    ctx.fillStyle = "#e8a33d"
                    ctx.font = "8px sans-serif"
                    ctx.fillText(lbl.substring(0, 14), xe + 2, pad + 10)
                }
            }

            // time axis labels
            ctx.fillStyle = theme.text_muted
            ctx.font = "9px sans-serif"
            ctx.fillText(pageSig._fmt(t0) + "s", plotX, h - 4)
            ctx.fillText(pageSig._fmt(t1) + "s", plotX + plotW - 30, h - 4)
            ctx.fillText("drag=pan  wheel=zoom", plotX + plotW / 2 - 50, h - 4)
        }
        function _msg(ctx, w, h, text) {
            ctx.fillStyle = theme.text_muted
            ctx.font = "12px sans-serif"
            ctx.fillText(text, 16, 28)
        }
        function _fmt(v) {
            return (Math.round(v * 100) / 100).toString()
        }
    }

    // pan: drag maps pixel delta → new window start via viewerPanTo
    MouseArea {
        id: panArea
        anchors.fill: parent
        hoverEnabled: true
        preventStealing: true
        onPressed: function(m) {
            box._panStart = m.x
            box._offsetStart = studioCtl.viewerInfo.t0 || 0
        }
        onPositionChanged: function(m) {
            if (!m.pressed) return
            var info = studioCtl.viewerInfo
            var span = (info.t1 || 0) - (info.t0 || 0)
            if (span <= 0) return
            var frac = (m.x - box._panStart) / Math.max(50, panArea.width - 80)
            var dur = info.duration_s || span
            var newStart = Math.max(0, Math.min(dur - span,
                box._offsetStart + frac * span))
            studioCtl.viewerPanTo(newStart, span)
        }
        onWheel: function(wheel) {
            var factor = wheel.angleDelta.y > 0 ? 0.8 : 1.25
            studioCtl.viewerZoom(factor)
        }
    }
}
