import QtQuick
import QtQuick.Layouts

// Signal viewer canvas — decimated trace rendering + drag pan / wheel zoom.
Rectangle {
    id: canvasBox
    radius: 8
    color: theme.bg
    border.color: theme.line
    clip: true

    Canvas {
        id: sigCanvas
        anchors.fill: parent
        anchors.margins: 6
        onPaint: pageSig.paint()
    }
    QtObject {
        id: pageSig
        function paint() {
            var ctx = sigCanvas.getContext("2d")
            ctx.reset()
            var rows = recordingsSignal.viewerRows
            var cols = recordingsSignal.viewerCols
            var data = recordingsSignal.viewerData
            var names = recordingsSignal.viewerNames
            var hasData = recordingsSignal.viewerHasData
            var w = sigCanvas.width, h = sigCanvas.height
            if (!hasData || rows === 0 || cols === 0) {
                ctx.fillStyle = theme.text_muted
                ctx.font = "12px sans-serif"
                var msg = recordingsSignal.viewerLoading ? "Loading window…"
                    : recordingsSignal.viewerError !== "" ? recordingsSignal.viewerError
                    : recordingsDetail.detail.canSignal ? "No data in this window."
                    : "Signal view unavailable — this file has no readable channel×time data or no sampling rate."
                ctx.fillText(msg, 16, 28)
                return
            }
            var gutter = 74
            var axisH = 18
            var pad = 6
            var plotX = gutter
            var plotW = Math.max(10, w - gutter - pad)
            var plotH = Math.max(10, h - pad * 2 - axisH)
            var laneH = plotH / rows
            var t0 = recordingsSignal.viewerT0
            var t1 = recordingsSignal.viewerT1
            var span = Math.max(1e-9, t1 - t0)
            var norm = recordingsSignal.viewerNormalize

            // lane separators + labels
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

            // traces (display-only autoscale or z-normalise)
            ctx.strokeStyle = theme.accent
            ctx.lineWidth = 1
            for (var r3 = 0; r3 < rows; r3++) {
                var base = r3 * cols
                var mid = pad + laneH * r3 + laneH / 2
                var mn = Infinity, mx = -Infinity, sum = 0, sq = 0
                for (var t = 0; t < cols; t++) {
                    var v = data[base + t]
                    if (v < mn) mn = v
                    if (v > mx) mx = v
                    sum += v
                }
                var range
                if (norm) {
                    var mean = sum / cols
                    for (var t2 = 0; t2 < cols; t2 += 4) {
                        var d = data[base + t2] - mean
                        sq += d * d
                    }
                    var std = Math.sqrt(sq / Math.ceil(cols / 4)) || 1
                    range = std * 4
                    mn = mean - std * 2
                    mx = mean + std * 2
                } else {
                    range = (mx - mn) || 1
                }
                var amp = laneH * 0.42
                ctx.beginPath()
                for (var t3 = 0; t3 < cols; t3++) {
                    var x = plotX + plotW * t3 / (cols - 1)
                    var y = mid - (data[base + t3] - (mn + mx) / 2) / range * amp * 2
                    if (t3 === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y)
                }
                ctx.stroke()
            }

            // event markers within the window
            var evs = recordingsAnnotations.eventRows
            if (evs) {
                ctx.strokeStyle = Qt.rgba(theme.warning.r, theme.warning.g, theme.warning.b, 0.7)
                ctx.fillStyle = theme.warning
                ctx.font = "9px sans-serif"
                for (var ei = 0; ei < evs.length; ei++) {
                    var on = evs[ei].onsetS
                    if (on === undefined || on < t0 || on > t1) continue
                    var ex = plotX + plotW * (on - t0) / span
                    ctx.beginPath()
                    ctx.moveTo(ex, pad)
                    ctx.lineTo(ex, pad + plotH)
                    ctx.stroke()
                    if (evs[ei].description && evs[ei].description.length > 0) {
                        ctx.fillText(evs[ei].description.substring(0, 12), ex + 2, pad + 9)
                    }
                }
            }

            // time axis (absolute seconds)
            var axisY = pad + plotH + 4
            ctx.strokeStyle = theme.line
            ctx.beginPath()
            ctx.moveTo(plotX, axisY)
            ctx.lineTo(plotX + plotW, axisY)
            ctx.stroke()
            ctx.fillStyle = theme.text_muted
            ctx.font = "10px sans-serif"
            var rawStep = span / 6
            var mag = Math.pow(10, Math.floor(Math.log10(rawStep)))
            var nn = rawStep / mag
            var step = (nn < 1.5 ? 1 : nn < 3.5 ? 2 : nn < 7.5 ? 5 : 10) * mag
            var firstTick = Math.ceil(t0 / step) * step
            for (var tt = firstTick; tt <= t1 + 1e-9; tt += step) {
                var xt = plotX + plotW * (tt - t0) / span
                ctx.beginPath()
                ctx.moveTo(xt, axisY)
                ctx.lineTo(xt, axisY + 4)
                ctx.stroke()
                var lbl = Math.abs(tt) < 10 ? tt.toFixed(2) : tt.toFixed(1)
                ctx.fillText(lbl + "s", xt + 3, axisY + 14)
            }
        }
    }

    // repaint whenever viewer or annotation state changes
    Connections {
        target: recordingsSignal
        function onViewerChanged() { sigCanvas.requestPaint() }
    }
    Connections {
        target: recordingsAnnotations
        function onEventsChanged() { sigCanvas.requestPaint() }
    }

    // pan (drag) + zoom (wheel, debounced)
    MouseArea {
        anchors.fill: parent
        acceptedButtons: Qt.LeftButton
        property real accum: 0
        property real lastX: 0
        onPressed: { accum = 0; lastX = mouse.x }
        onPositionChanged: {
            if (pressed) { accum += mouse.x - lastX; lastX = mouse.x }
        }
        onReleased: {
            if (Math.abs(accum) > 4) {
                var frac = accum / Math.max(50, parent.width - 90)
                recordingsSignal.viewerPan(frac)
            }
        }
        cursorShape: Qt.SizeHorCursor
        z: 1
    }
    WheelHandler {
        id: wheelH
        property real factor: 1
        onWheel: function(event) {
            wheelH.factor *= (event.angleDelta.y > 0 ? 0.75 : 1.33)
            zoomDebounce.restart()
            event.accepted = true
        }
    }
    Timer {
        id: zoomDebounce
        interval: 180
        onTriggered: {
            var f = wheelH.factor
            wheelH.factor = 1
            if (Math.abs(f - 1) > 0.01) recordingsSignal.viewerZoom(f)
        }
    }
}
