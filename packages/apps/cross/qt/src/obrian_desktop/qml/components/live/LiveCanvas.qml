import QtQuick
import QtQuick.Layouts

// Live scrolling signal canvas — latest window, per-lane autoscale.
// Unlike the studio viewer there is no pan/zoom: live means now.
Rectangle {
    id: box
    Layout.fillWidth: true
    implicitHeight: 280
    radius: 8
    color: theme.bg
    border.color: theme.line
    clip: true

    Canvas {
        id: sigCanvas
        anchors.fill: parent
        anchors.margins: 6
        onPaint: painter.paint()
    }

    Connections {
        target: liveCtl
        function onFrameChanged() { sigCanvas.requestPaint() }
    }

    QtObject {
        id: painter
        function paint() {
            var ctx = sigCanvas.getContext("2d")
            ctx.reset()
            var rows = liveCtl.signalRows
            var names = liveCtl.channelNames
            var w = sigCanvas.width, h = sigCanvas.height
            ctx.font = "11px sans-serif"
            if (!rows || rows.length === 0) {
                ctx.fillStyle = theme.text_muted
                var msg = liveCtl.active ? "Waiting for first window…"
                          : "Pick a stream and model, then start streaming."
                ctx.fillText(msg, 16, h / 2)
                return
            }
            var gutter = 74
            var pad = 6
            var plotX = gutter
            var plotW = Math.max(10, w - gutter - pad)
            var plotH = Math.max(10, h - pad * 2)
            var nRows = rows.length
            var laneH = plotH / nRows

            for (var r = 0; r <= nRows; r++) {
                ctx.strokeStyle = theme.line
                ctx.lineWidth = 1
                ctx.beginPath()
                ctx.moveTo(plotX, pad + laneH * r)
                ctx.lineTo(plotX + plotW, pad + laneH * r)
                ctx.stroke()
            }
            ctx.font = "10px sans-serif"
            for (var r2 = 0; r2 < nRows; r2++) {
                var nm = r2 < names.length ? names[r2] : "CH" + (r2 + 1)
                if (nm.length > 11) nm = nm.substring(0, 10) + "…"
                ctx.fillStyle = theme.text_muted
                ctx.fillText(nm, pad, pad + laneH * r2 + laneH / 2 + 3)
            }

            ctx.strokeStyle = theme.accent
            ctx.lineWidth = 1
            for (var r3 = 0; r3 < nRows; r3++) {
                var series = rows[r3]
                var n = series.length
                if (!n) continue
                var mn = series[0], mx = series[0]
                for (var i = 1; i < n; i++) {
                    if (series[i] < mn) mn = series[i]
                    if (series[i] > mx) mx = series[i]
                }
                var rng = mx - mn
                if (rng < 1e-12) rng = 1e-12
                var mid = (mx + mn) / 2
                var laneMid = pad + laneH * r3 + laneH / 2
                var half = laneH / 2 * 0.85
                ctx.beginPath()
                for (var j = 0; j < n; j++) {
                    var x = plotX + (j / Math.max(1, n - 1)) * plotW
                    var y = laneMid - ((series[j] - mid) / rng) * half
                    if (j === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y)
                }
                ctx.stroke()
            }
        }
    }
}
