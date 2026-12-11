import QtQuick
import QtQuick.Layouts
import QtQuick.Controls
import "../components"

Item {
    id: page


    // -- browse view ------------------------------------------------------------
    Item {
        anchors.fill: parent
        visible: !recordingsCtl.detailVisible

        Flickable {
            anchors.fill: parent
            contentHeight: browseCol.implicitHeight + 48
            clip: true

            ColumnLayout {
                id: browseCol
                width: page.width - 48
                x: 24
                y: 24
                spacing: 16

                RowLayout {
                    Layout.fillWidth: true
                    spacing: 24
                    ColumnLayout {
                        spacing: 4
                        Layout.fillWidth: true
                        Text {
                            text: "Recordings"
                            color: theme.text
                            font.pixelSize: 24
                            font.weight: Font.Bold
                            font.letterSpacing: -0.3
                        }
                        Text {
                            Layout.fillWidth: true
                            text: "Neural recordings in your local library."
                            color: theme.text_secondary
                            font.pixelSize: 13
                            elide: Text.ElideRight
                        }
                    }
                    // Header actions — icon+text, collapse to icon-only on narrow
                    Row {
                        spacing: 8
                        AppButton {
                            text: page.width > 560 ? "Import recording" : ""
                            iconName: "recordings"
                            ToolTip.visible: hovered && page.width <= 560
                            ToolTip.text: "Import recording"
                            ToolTip.delay: 300
                            onClicked: recordingsCtl.openImport()
                        }
                        AppButton {
                            text: page.width > 560 ? "Refresh" : ""
                            iconName: "overview"
                            kind: "ghost"
                            ToolTip.visible: hovered && page.width <= 560
                            ToolTip.text: "Refresh"
                            ToolTip.delay: 300
                            onClicked: recordingsCtl.refresh()
                        }
                    }
                }

                // Search row
                RowLayout {
                    Layout.fillWidth: true
                    spacing: 12
                    Text {
                        text: recordingsCtl.countText
                        color: theme.text_muted
                        font.pixelSize: 12
                    }
                    Item { Layout.fillWidth: true }
                    Input {
                        id: searchInput
                        Layout.preferredWidth: 260
                        placeholderText: "Search recordings…"
                        onTextChanged: searchDebounce.restart()
                        Timer {
                            id: searchDebounce
                            interval: 250
                            onTriggered: recordingsCtl.setSearchText(searchInput.text)
                        }
                    }
                }

                // Empty state
                Card {
                    Layout.fillWidth: true
                    Layout.preferredHeight: 200
                    visible: recordingsCtl.isEmpty
                    EmptyState {
                        anchors.fill: parent
                        iconName: "recordings"
                        titleText: "No recordings yet"
                        messageText: "Import .npy, .fif, .edf, .vhdr or other supported formats."
                        actionText: "Import recording"
                        actionIconName: "recordings"
                        onActionClicked: recordingsCtl.openImport()
                    }
                }

                Text {
                    Layout.fillWidth: true
                    visible: !recordingsCtl.isEmpty && recordingsCtl.items.length === 0
                    text: "No recordings match your search."
                    color: theme.text_muted
                    font.pixelSize: 13
                    horizontalAlignment: Text.AlignHCenter
                    topPadding: 30
                }

                // Card grid — 3 → 2 → 1 columns
                Rectangle {
                    Layout.fillWidth: true
                    visible: recordingsCtl.items.length > 0
                    radius: 10
                    color: theme.line
                    border.color: theme.line
                    border.width: 1
                    clip: true
                    implicitHeight: grid.childrenRect.height + 2

                    Grid {
                    id: grid
                    anchors.fill: parent
                    anchors.margins: 1
                    columns: page.width > 980 ? 3 : page.width > 620 ? 2 : 1
                    columnSpacing: 1
                    rowSpacing: 1

                    Repeater {
                        model: recordingsCtl.items
                        delegate: Rectangle {
                            width: Math.floor((grid.width - grid.columnSpacing * (grid.columns - 1)) / grid.columns)
                            height: cardCol.implicitHeight + 28
                            color: cardArea.containsMouse ? theme.hover : theme.bg

                            ColumnLayout {
                                id: cardCol
                                anchors.fill: parent
                                anchors.margins: 14
                                spacing: 6
                                RowLayout {
                                    Layout.fillWidth: true
                                    spacing: 8
                                    Text {
                                        text: modelData.name
                                        color: theme.text
                                        font.pixelSize: 14
                                        font.weight: Font.DemiBold
                                        elide: Text.ElideRight
                                        Layout.fillWidth: true
                                    }
                                    Badge { text: modelData.badgeText; kind: "accent" }
                                }
                                Text {
                                    text: modelData.sub
                                    color: theme.text_muted
                                    font.pixelSize: 12
                                    elide: Text.ElideRight
                                    Layout.fillWidth: true
                                }
                                Text {
                                    text: modelData.added
                                    color: theme.text_muted
                                    font.pixelSize: 11
                                }
                            }
                            MouseArea {
                                id: cardArea
                                anchors.fill: parent
                                hoverEnabled: true
                                cursorShape: Qt.PointingHandCursor
                                onClicked: recordingsCtl.openRecording(modelData.id)
                            }
                        }
                    }
                }
                }


                Item { Layout.preferredHeight: 24 }
            }
        }
    }

    // -- detail view --------------------------------------------------------------
    Item {
        anchors.fill: parent
        visible: recordingsCtl.detailVisible

        ColumnLayout {
            anchors.fill: parent
            anchors.margins: 24
            spacing: 14

            RowLayout {
                Layout.fillWidth: true
                spacing: 10
                Item {
                    Layout.preferredWidth: 120
                    Layout.preferredHeight: 32
                    Row {
                        anchors.verticalCenter: parent.verticalCenter
                        spacing: 4
                        Icon { name: "chevron-left"; iconSize: 15; color: theme.accent }
                        Text {
                            anchors.verticalCenter: parent.verticalCenter
                            text: "Recordings"
                            color: theme.accent
                            font.pixelSize: 13
                            font.weight: Font.DemiBold
                        }
                    }
                    MouseArea {
                        anchors.fill: parent
                        cursorShape: Qt.PointingHandCursor
                        onClicked: recordingsCtl.closeDetail()
                    }
                }
                Text {
                    text: recordingsCtl.detail.name
                    color: theme.text
                    font.pixelSize: 20
                    font.weight: Font.Bold
                    elide: Text.ElideRight
                    Layout.fillWidth: true
                }
                AppButton {
                    text: "Remove"
                    kind: "danger"
                    enabled: recordingsCtl.detail.removeEnabled
                    onClicked: recordingsCtl.requestRemove()
                }
            }

            // Tabs: Details | Signal
            Row {
                spacing: 4
                Repeater {
                    model: [
                        { key: "details", label: "Details" },
                        { key: "signal", label: "Signal" }
                    ]
                    delegate: Item {
                        width: tabLabel.implicitWidth + 18
                        height: 30
                        Rectangle {
                            anchors.fill: parent
                            color: "transparent"
                            Rectangle {
                                anchors.bottom: parent.bottom
                                width: parent.width
                                height: 2
                                color: tabKey === modelData.key ? theme.accent : "transparent"
                            }
                        }
                        Text {
                            id: tabLabel
                            anchors.centerIn: parent
                            text: modelData.label
                            color: tabKey === modelData.key ? theme.text : theme.text_muted
                            font.pixelSize: 13
                            font.weight: tabKey === modelData.key ? Font.DemiBold : Font.Normal
                        }
                        MouseArea {
                            anchors.fill: parent
                            cursorShape: Qt.PointingHandCursor
                            onClicked: tabKey = modelData.key
                        }
                    }
                }
            }

            // Details tab
            Card {
                Layout.fillWidth: true
                Layout.fillHeight: true
                visible: tabKey === "details"
                Flickable {
                    anchors.fill: parent
                    anchors.margins: 16
                    contentHeight: metaText.implicitHeight + findingsCol.implicitHeight + 20
                    clip: true
                    Column {
                        width: parent.width
                        spacing: 12
                        Text {
                            id: metaText
                            width: parent.width
                            text: recordingsCtl.detail.meta
                            color: theme.text_secondary
                            font.pixelSize: 13
                            font.family: "monospace"
                            wrapMode: Text.WrapAnywhere
                        }
                        Column {
                            id: findingsCol
                            width: parent.width
                            spacing: 6
                            Repeater {
                                model: recordingsCtl.detail.findings
                                delegate: Row {
                                    spacing: 8
                                    Rectangle {
                                        width: 8; height: 8; radius: 4
                                        anchors.verticalCenter: parent.verticalCenter
                                        color: modelData.kind === "success" ? theme.success
                                            : modelData.kind === "warning" ? theme.warning
                                            : modelData.kind === "error" ? theme.error : theme.text_muted
                                    }
                                    Text {
                                        text: modelData.text
                                        color: theme.text_secondary
                                        font.pixelSize: 12
                                        wrapMode: Text.WordWrap
                                        width: parent.width - 16
                                    }
                                }
                            }
                        }
                    }
                }
            }

            // Signal tab
            Card {
                Layout.fillWidth: true
                Layout.fillHeight: true
                visible: tabKey === "signal"
                ColumnLayout {
                    anchors.fill: parent
                    anchors.margins: 16
                    spacing: 10
                    RowLayout {
                        Layout.fillWidth: true
                        Text {
                            text: recordingsCtl.previewChannels.length > 0
                                ? recordingsCtl.previewChannels.length + " channels · " + recordingsCtl.previewSfreq.toFixed(1) + " Hz"
                                : "No preview loaded"
                            color: theme.text_muted
                            font.pixelSize: 12
                        }
                        Item { Layout.fillWidth: true }
                        AppButton {
                            text: "Preview signal"
                            iconName: "recordings"
                            kind: "ghost"
                            enabled: recordingsCtl.detail.previewEnabled
                            onClicked: recordingsCtl.requestPreview()
                        }
                    }
                    Rectangle {
                        Layout.fillWidth: true
                        Layout.fillHeight: true
                        radius: 8
                        color: theme.bg
                        border.color: theme.line
                        Canvas {
                            id: signalCanvas
                            anchors.fill: parent
                            anchors.margins: 8
                            onPaint: {
                                var ctx = getContext("2d")
                                ctx.reset()
                                var rows = recordingsCtl.previewRows
                                var data = recordingsCtl.previewData
                                var cols = Math.min(recordingsCtl.previewCols, Math.floor(data.length / Math.max(rows, 1)))
                                var names = recordingsCtl.previewChannels
                                var sfreq = recordingsCtl.previewSfreq
                                if (rows === 0 || cols === 0 || data.length === 0) {
                                    ctx.fillStyle = theme.text_muted
                                    ctx.font = "12px sans-serif"
                                    ctx.fillText("Click “Preview signal” to render channels.", 16, 24)
                                    return
                                }
                                var w = width, h = height
                                var gutter = 72          // channel labels
                                var axisH = 20           // time axis strip
                                var pad = 8
                                var plotX = gutter
                                var plotW = w - gutter - pad
                                var plotH = h - pad * 2 - axisH
                                var laneH = plotH / rows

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
                                    if (nm.length > 10) nm = nm.substring(0, 9) + "…"
                                    ctx.fillStyle = theme.text_muted
                                    ctx.fillText(nm, pad, pad + laneH * r2 + laneH / 2 + 3)
                                }

                                // traces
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
                                    var range = (mx - mn) || 1
                                    var amp = laneH * 0.42
                                    ctx.beginPath()
                                    for (var t2 = 0; t2 < cols; t2++) {
                                        var x = plotX + plotW * t2 / (cols - 1)
                                        var y = mid - (data[base + t2] - (mn + mx) / 2) / range * amp * 2
                                        if (t2 === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y)
                                    }
                                    ctx.stroke()
                                }

                                // time axis
                                var duration = sfreq > 0 ? (cols - 1) / sfreq : 0
                                if (duration > 0) {
                                    var rawStep = duration / 6
                                    var mag = Math.pow(10, Math.floor(Math.log10(rawStep)))
                                    var norm = rawStep / mag
                                    var step = (norm < 1.5 ? 1 : norm < 3.5 ? 2 : norm < 7.5 ? 5 : 10) * mag
                                    var axisY = pad + plotH + 4
                                    ctx.strokeStyle = theme.line
                                    ctx.beginPath()
                                    ctx.moveTo(plotX, axisY)
                                    ctx.lineTo(plotX + plotW, axisY)
                                    ctx.stroke()
                                    ctx.fillStyle = theme.text_muted
                                    ctx.font = "10px sans-serif"
                                    for (var tt = 0; tt <= duration + 1e-9; tt += step) {
                                        var xt = plotX + plotW * tt / duration
                                        ctx.beginPath()
                                        ctx.moveTo(xt, axisY)
                                        ctx.lineTo(xt, axisY + 4)
                                        ctx.stroke()
                                        var lbl = tt < 10 ? tt.toFixed(1) : Math.round(tt).toString()
                                        ctx.fillText(lbl + "s", xt + 3, axisY + 14)
                                    }
                                }
                            }
                            Connections {
                                target: recordingsCtl
                                function onPreviewChanged() { signalCanvas.requestPaint() }
                            }
                        }
                    }
                }
            }

            Item { Layout.preferredHeight: 8 }
        }
    }

    property string tabKey: "details"
}