import QtQuick
import QtQuick.Layouts

// Latest embedding — first dimensions as a bar strip + dim count.
Rectangle {
    id: strip
    Layout.fillWidth: true
    implicitHeight: 84
    radius: 8
    color: theme.bg
    border.color: theme.line

    RowLayout {
        anchors.fill: parent
        anchors.margins: 10
        spacing: 12

        ColumnLayout {
            spacing: 2
            Text {
                text: "Embedding"
                color: theme.text_secondary
                font.pixelSize: 10
            }
            Text {
                text: liveCtl.embeddingDim > 0 ? liveCtl.embeddingDim + " dims" : "—"
                color: theme.text
                font.pixelSize: 12
                font.weight: Font.Medium
            }
            Text {
                visible: liveCtl.sfreq > 0
                text: liveCtl.sfreq + " Hz · window " + liveCtl.windowIndex
                color: theme.text_muted
                font.pixelSize: 9
            }
        }

        Canvas {
            id: embCanvas
            Layout.fillWidth: true
            Layout.fillHeight: true
            onPaint: {
                var ctx = getContext("2d")
                ctx.reset()
                var vals = liveCtl.embeddingPreview
                if (!vals || vals.length === 0) {
                    ctx.fillStyle = theme.text_muted
                    ctx.font = "10px sans-serif"
                    ctx.fillText("embedding preview (first 8 dims)", 8, height / 2)
                    return
                }
                var mx = 1e-12
                for (var i = 0; i < vals.length; i++) {
                    if (Math.abs(vals[i]) > mx) mx = Math.abs(vals[i])
                }
                var bw = width / vals.length
                var midY = height / 2
                for (var j = 0; j < vals.length; j++) {
                    var hgt = (vals[j] / mx) * (height / 2 - 4)
                    ctx.fillStyle = vals[j] >= 0 ? theme.accent : theme.warning
                    ctx.fillRect(j * bw + 2, hgt >= 0 ? midY - hgt : midY, bw - 4, Math.abs(hgt) || 1)
                }
            }
        }
    }

    Connections {
        target: liveCtl
        function onFrameChanged() { embCanvas.requestPaint() }
    }
}
