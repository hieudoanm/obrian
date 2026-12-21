import QtQuick
import QtQuick.Layouts
import QtQuick.Controls
import Qt.labs.platform as Labs
import "../components"

Item {
    id: page

    property string tabKey: "overview"
    // annotation form state
    property string annEditId: ""
    property bool annEditing: false
    // viewer drag state
    property real dragAccumX: 0
    property real lastMouseX: 0
    // compare picker dialog
    property bool compareDialogOpen: false

    // -- helpers -----------------------------------------------------------------
    function fmtOpts(raw, anyText, fmtFn) {
        var labels = [anyText]
        var values = [""]
        for (var i = 1; i < raw.length; i++) {
            labels.push(fmtFn ? fmtFn(raw[i]) : raw[i])
            values.push(raw[i])
        }
        return { labels: labels, values: values }
    }
    function upperOr(v, fallback) { return v && v !== "" ? String(v).toUpperCase() : (fallback || "—") }

    // dynamic filter option models (rebuilt when the library changes)
    property var modOpts: ({ labels: ["Any modality"], values: [""] })
    property var fmtOptsModel: ({ labels: ["Any format"], values: [""] })
    property var statusOptsModel: ({
        labels: ["Any status", "OK", "Error", "Missing", "Not inspected"],
        values: ["", "ok", "error", "missing", "unknown"]
    })
    property var sortOptsModel: ({ labels: [], values: [] })
    property var bucketLabels: ({
        sfreq: ["Any rate", "< 64 Hz", "64–256 Hz", "> 256 Hz"],
        channels: ["Any count", "≤ 19", "20–64", "> 64"],
        duration: ["Any length", "< 1 min", "1–10 min", "> 10 min"]
    })

    function rebuildFilterModels() {
        modOpts = page.fmtOpts(recordingsCtl.modalityFilters, "Any modality",
            function(v) { return v === "unknown" ? "Unknown" : v.toUpperCase() })
        fmtOptsModel = page.fmtOpts(recordingsCtl.formatFilters, "Any format",
            function(v) { return v === "unknown" ? "Unknown" : v.toUpperCase() })
        var sl = [], sv = []
        var so = recordingsCtl.sortOptions
        for (var i = 0; i < so.length; i++) { sl.push(so[i].label); sv.push(so[i].key) }
        sortOptsModel = { labels: sl, values: sv }
    }
    Component.onCompleted: rebuildFilterModels()
    Connections {
        target: recordingsCtl
        function onItemsChanged() { page.rebuildFilterModels() }
    }

    // bucket combos use parallel label/value arrays
    function bucketOpts(bucketKey) {
        var raw = bucketKey === "sfreq" ? recordingsCtl.sfreqBuckets
            : bucketKey === "channels" ? recordingsCtl.channelBuckets
            : recordingsCtl.durationBuckets
        var labels = page.bucketLabels[bucketKey]
        return { labels: labels, values: raw }
    }

    // -- browse view ---------------------------------------------------------------
    Item {
        anchors.fill: parent
        visible: !recordingsCtl.detailVisible

        DropArea {
            id: dropArea
            anchors.fill: parent
            onEntered: function(drag) {
                if (drag.hasUrls) drag.accepted = true
            }
            onDropped: function(drop) {
                var paths = []
                for (var i = 0; i < drop.urls.length; i++) {
                    var u = drop.urls[i]
                    if (u.scheme === "file") paths.push(decodeURIComponent(u.path))
                }
                if (paths.length) recordingsCtl.importPaths(paths)
            }
            Rectangle {
                anchors.fill: parent
                visible: dropArea.containsDrag
                color: Qt.rgba(theme.accent.r, theme.accent.g, theme.accent.b, 0.08)
                border.color: theme.accent
                border.width: 2
                radius: 12
                Text {
                    anchors.centerIn: parent
                    text: "Drop recordings to import"
                    color: theme.accent
                    font.pixelSize: 16
                    font.weight: Font.DemiBold
                }
            }
        }

        Flickable {
            anchors.fill: parent
            contentHeight: browseCol.implicitHeight + 48
            clip: true

            ColumnLayout {
                id: browseCol
                width: page.width - 48
                x: 24
                y: 24
                spacing: 14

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
                            text: "Neural recordings in your local library. Drag & drop files to import."
                            color: theme.text_secondary
                            font.pixelSize: 13
                            elide: Text.ElideRight
                        }
                    }
                    Row {
                        spacing: 8
                        AppButton {
                            text: page.width > 640 ? "Import" : ""
                            iconName: "recordings"
                            ToolTip.visible: hovered && page.width <= 640
                            ToolTip.text: "Import recording…"
                            ToolTip.delay: 300
                            onClicked: recordingsCtl.requestImport()
                        }
                        AppButton {
                            text: page.width > 640 ? "Import files…" : ""
                            iconName: "models"
                            kind: "ghost"
                            ToolTip.visible: hovered && page.width <= 640
                            ToolTip.text: "Import multiple files"
                            ToolTip.delay: 300
                            onClicked: multiImportDialog.open()
                        }
                        AppButton {
                            text: page.width > 640 ? "Refresh" : ""
                            iconName: "overview"
                            kind: "ghost"
                            ToolTip.visible: hovered && page.width <= 640
                            ToolTip.text: "Refresh"
                            ToolTip.delay: 300
                            onClicked: recordingsCtl.refresh()
                        }
                    }
                }

                // search + filters
                Flow {
                    Layout.fillWidth: true
                    spacing: 10
                    Item { Layout.fillWidth: true }
                    Input {
                        id: searchInput
                        Layout.preferredWidth: Math.min(280, page.width - 560)
                        Layout.minimumWidth: 160
                        placeholderText: "Search name, path, subject, task…"
                        onTextChanged: searchDebounce.restart()
                        Timer {
                            id: searchDebounce
                            interval: 250
                            onTriggered: recordingsCtl.setSearchText(searchInput.text)
                        }
                    }
                }
                Flow {
                    Layout.fillWidth: true
                    spacing: 8
                    OptionCombo {
                        model: page.modOpts.labels
                        optionValues: page.modOpts.values
                        implicitWidth: 130
                        onChosen: function(v) { recordingsCtl.setModalityFilter(v) }
                    }
                    OptionCombo {
                        model: page.fmtOptsModel.labels
                        optionValues: page.fmtOptsModel.values
                        implicitWidth: 120
                        onChosen: function(v) { recordingsCtl.setFormatFilter(v) }
                    }
                    OptionCombo {
                        model: page.bucketOpts("sfreq").labels
                        optionValues: page.bucketOpts("sfreq").values
                        implicitWidth: 120
                        onChosen: function(v) { recordingsCtl.setSfreqFilter(v) }
                    }
                    OptionCombo {
                        model: page.bucketOpts("channels").labels
                        optionValues: page.bucketOpts("channels").values
                        implicitWidth: 110
                        onChosen: function(v) { recordingsCtl.setChannelFilter(v) }
                    }
                    OptionCombo {
                        model: page.bucketOpts("duration").labels
                        optionValues: page.bucketOpts("duration").values
                        implicitWidth: 120
                        onChosen: function(v) { recordingsCtl.setDurationFilter(v) }
                    }
                    OptionCombo {
                        model: page.statusOptsModel.labels
                        optionValues: page.statusOptsModel.values
                        implicitWidth: 130
                        onChosen: function(v) { recordingsCtl.setStatusFilter(v) }
                    }
                    Item { Layout.fillWidth: true }
                    Text {
                        text: recordingsCtl.countText
                        color: theme.text_muted
                        font.pixelSize: 12
                    }
                    OptionCombo {
                        model: page.sortOptsModel.labels
                        optionValues: page.sortOptsModel.values
                        implicitWidth: 150
                        onChosen: function(v) { recordingsCtl.setSort(v) }
                    }
                }

                Card {
                    Layout.fillWidth: true
                    Layout.preferredHeight: 200
                    visible: recordingsCtl.isEmpty
                    EmptyState {
                        anchors.fill: parent
                        iconName: "recordings"
                        titleText: "No recordings yet"
                        messageText: "Import .npy, .fif, .edf, .vhdr, .snirf or other supported formats — or drop files anywhere on this page."
                        actionText: "Import recording"
                        actionIconName: "recordings"
                        onActionClicked: recordingsCtl.requestImport()
                    }
                }

                Text {
                    Layout.fillWidth: true
                    visible: !recordingsCtl.isEmpty && recordingsCtl.items.length === 0
                    text: "No recordings match the current filters."
                    color: theme.text_muted
                    font.pixelSize: 13
                    horizontalAlignment: Text.AlignHCenter
                    topPadding: 30
                }

                // card grid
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
                                        Badge {
                                            visible: modelData.missing
                                            text: "missing"
                                            kind: "warning"
                                        }
                                        Badge {
                                            visible: modelData.derived
                                            text: "derived"
                                            kind: "neutral"
                                        }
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

    // -- detail view ------------------------------------------------------------------
    Item {
        anchors.fill: parent
        visible: recordingsCtl.detailVisible

        ColumnLayout {
            anchors.fill: parent
            anchors.margins: 24
            spacing: 12

            // header
            RowLayout {
                Layout.fillWidth: true
                spacing: 10
                Item {
                    Layout.preferredWidth: 110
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
                ColumnLayout {
                    spacing: 2
                    Layout.fillWidth: true
                    Text {
                        text: recordingsCtl.detail.name
                        color: theme.text
                        font.pixelSize: 19
                        font.weight: Font.Bold
                        elide: Text.ElideRight
                        Layout.fillWidth: true
                    }
                    Row {
                        spacing: 8
                        Badge { text: recordingsCtl.detail.modality; kind: "accent" }
                        Badge { text: recordingsCtl.detail.format; kind: "neutral" }
                        Badge {
                            visible: recordingsCtl.detail.derived
                            text: "derived"
                            kind: "neutral"
                        }
                        Badge {
                            visible: recordingsCtl.detail.missing
                            text: "file missing"
                            kind: "warning"
                        }
                        Text {
                            text: recordingsCtl.detail.statusText
                            color: recordingsCtl.detail.missing ? theme.warning : theme.text_muted
                            font.pixelSize: 11
                        }
                    }
                }
                // actions
                Flow {
                    Layout.alignment: Qt.AlignRight
                    spacing: 6
                    AppButton { text: "Compare"; kind: "ghost"; onClicked: recordingsCtl.startCompare() }
                    AppButton { text: "Validate"; kind: "ghost"; onClicked: recordingsCtl.validateRecording() }
                    AppButton { text: "Locate"; kind: "ghost"; onClicked: recordingsCtl.requestLocate() }
                    AppButton { text: "Metadata"; kind: "ghost"; onClicked: recordingsCtl.requestExportMetadata() }
                    AppButton { text: "Experiment"; kind: "ghost"; onClicked: recordingsCtl.useInExperiment() }
                    AppButton {
                        visible: recordingsCtl.detail.missing
                        text: "Relink…"
                        kind: "ghost"
                        onClicked: recordingsCtl.requestRelink()
                    }
                    AppButton { text: "Remove"; kind: "danger"; onClicked: recordingsCtl.requestRemove() }
                }
            }

            // missing banner
            Rectangle {
                Layout.fillWidth: true
                visible: recordingsCtl.detail.missing
                radius: 8
                color: Qt.rgba(theme.warning.r, theme.warning.g, theme.warning.b, 0.10)
                border.color: theme.warning
                implicitHeight: missText.implicitHeight + 20
                Text {
                    id: missText
                    anchors.fill: parent
                    anchors.margins: 10
                    text: "Source file not found: " + recordingsCtl.detail.path +
                          "\nUse “Relink…” to point this entry at the moved file. The library entry and its annotations are preserved."
                    color: theme.text_secondary
                    font.pixelSize: 12
                    wrapMode: Text.WordWrap
                }
            }

            // tabs
            Row {
                spacing: 4
                Repeater {
                    model: [
                        { key: "overview", label: "Overview" },
                        { key: "channels", label: "Channels" },
                        { key: "signal", label: "Signal" },
                        { key: "events", label: "Events & Annotations" },
                        { key: "spatial", label: "Spatial" },
                        { key: "metadata", label: "Metadata" },
                        { key: "compare", label: "Compare" }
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

            // -- Overview tab ---------------------------------------------------------
            Card {
                Layout.fillWidth: true
                Layout.fillHeight: true
                visible: tabKey === "overview"
                Flickable {
                    anchors.fill: parent
                    anchors.margins: 16
                    contentHeight: ovCol.implicitHeight
                    clip: true
                    ColumnLayout {
                        id: ovCol
                        width: parent.width
                        spacing: 14

                        GridLayout {
                            columns: page.width > 900 ? 4 : 2
                            columnSpacing: 28
                            rowSpacing: 8
                            Repeater {
                                model: recordingsCtl.overviewRows
                                delegate: RowLayout {
                                    spacing: 8
                                    Layout.minimumWidth: 200
                                    Text {
                                        text: modelData.k
                                        color: theme.text_muted
                                        font.pixelSize: 12
                                        Layout.preferredWidth: 110
                                    }
                                    Text {
                                        text: modelData.v
                                        color: theme.text_secondary
                                        font.pixelSize: 12
                                        font.family: "monospace"
                                        elide: Text.ElideRight
                                        Layout.fillWidth: true
                                    }
                                }
                            }
                        }

                        Column {
                            width: parent.width
                            spacing: 6
                            Text {
                                text: "Validation"
                                color: theme.text
                                font.pixelSize: 13
                                font.weight: Font.DemiBold
                            }
                            Repeater {
                                model: recordingsCtl.findings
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

            // -- Channels tab ------------------------------------------------------------
            Card {
                Layout.fillWidth: true
                Layout.fillHeight: true
                visible: tabKey === "channels"
                ColumnLayout {
                    anchors.fill: parent
                    anchors.margins: 12
                    spacing: 8
                    RowLayout {
                        Layout.fillWidth: true
                        Text {
                            text: recordingsCtl.channelRows.length + " channels · " + recordingsCtl.visibleChannelCount + " shown in viewer"
                            color: theme.text_muted
                            font.pixelSize: 12
                        }
                        Item { Layout.fillWidth: true }
                        AppButton { text: "All"; kind: "ghost"; onClicked: recordingsCtl.setAllChannelsVisible(true) }
                        AppButton { text: "None"; kind: "ghost"; onClicked: recordingsCtl.setAllChannelsVisible(false) }
                    }
                    Rectangle {
                        Layout.fillWidth: true
                        Layout.fillHeight: true
                        radius: 8
                        color: theme.bg
                        border.color: theme.line
                        ListView {
                            anchors.fill: parent
                            anchors.margins: 6
                            clip: true
                            model: recordingsCtl.channelRows
                            delegate: Rectangle {
                                width: ListView.view.width
                                height: 26
                                radius: 5
                                color: chMouse.containsMouse ? theme.hover : "transparent"
                                RowLayout {
                                    anchors.fill: parent
                                    anchors.leftMargin: 8
                                    spacing: 10
                                    Rectangle {
                                        width: 14; height: 14; radius: 3
                                        Layout.alignment: Qt.AlignVCenter
                                        color: modelData.visible ? theme.accent : "transparent"
                                        border.color: modelData.visible ? theme.accent : theme.border
                                        border.width: 1
                                        Text {
                                            visible: modelData.visible
                                            anchors.centerIn: parent
                                            text: "✓"
                                            color: theme.on_accent
                                            font.pixelSize: 10
                                            font.weight: Font.Bold
                                        }
                                    }
                                    Text {
                                        text: modelData.name
                                        color: modelData.bad ? theme.error : theme.text
                                        font.pixelSize: 12
                                        font.family: "monospace"
                                        Layout.preferredWidth: 140
                                        elide: Text.ElideRight
                                    }
                                    Text {
                                        text: modelData.type
                                        color: theme.text_muted
                                        font.pixelSize: 11
                                        Layout.preferredWidth: 110
                                        elide: Text.ElideRight
                                    }
                                    Text {
                                        text: modelData.unit
                                        color: theme.text_muted
                                        font.pixelSize: 11
                                        Layout.preferredWidth: 60
                                    }
                                    Badge {
                                        visible: modelData.bad
                                        text: "bad"
                                        kind: "error"
                                    }
                                    Text {
                                        visible: modelData.hasPos
                                        text: "◉"
                                        color: theme.accent
                                        font.pixelSize: 10
                                    }
                                    Text {
                                        visible: !modelData.hasPos && modelData.type !== "—"
                                        text: "no pos"
                                        color: theme.text_muted
                                        font.pixelSize: 10
                                        opacity: 0.6
                                    }
                                }
                                MouseArea {
                                    id: chMouse
                                    anchors.fill: parent
                                    hoverEnabled: true
                                    cursorShape: Qt.PointingHandCursor
                                    onClicked: recordingsCtl.toggleChannelVisible(modelData.name)
                                }
                            }
                        }
                    }
                }
            }

            // -- Signal tab -----------------------------------------------------------------
            Card {
                Layout.fillWidth: true
                Layout.fillHeight: true
                visible: tabKey === "signal"
                RowLayout {
                    anchors.fill: parent
                    anchors.margins: 12
                    spacing: 10

                    // channel toggle rail
                    Rectangle {
                        Layout.preferredWidth: 170
                        Layout.fillHeight: true
                        radius: 8
                        color: theme.bg
                        border.color: theme.line
                        ColumnLayout {
                            anchors.fill: parent
                            anchors.margins: 8
                            spacing: 6
                            RowLayout {
                                Layout.fillWidth: true
                                Text {
                                    text: "Channels (" + recordingsCtl.visibleChannelCount + ")"
                                    color: theme.text_muted
                                    font.pixelSize: 11
                                    font.weight: Font.DemiBold
                                }
                                AppButton { text: "All"; kind: "ghost"; onClicked: recordingsCtl.setAllChannelsVisible(true) }
                            }
                            Flickable {
                                Layout.fillWidth: true
                                Layout.fillHeight: true
                                contentHeight: chRailCol.implicitHeight
                                clip: true
                                Column {
                                    id: chRailCol
                                    width: parent.width
                                    spacing: 2
                                    Repeater {
                                        model: recordingsCtl.channelRows
                                        delegate: Rectangle {
                                            width: chRailCol.width
                                            height: 22
                                            radius: 4
                                            color: railMouse.containsMouse ? theme.hover : "transparent"
                                            Row {
                                                anchors.fill: parent
                                                anchors.leftMargin: 6
                                                spacing: 6
                                                Rectangle {
                                                    width: 11; height: 11; radius: 2
                                                    anchors.verticalCenter: parent.verticalCenter
                                                    color: modelData.visible ? theme.accent : "transparent"
                                                    border.color: modelData.visible ? theme.accent : theme.border
                                                }
                                                Text {
                                                    anchors.verticalCenter: parent.verticalCenter
                                                    text: modelData.name
                                                    color: modelData.visible ? theme.text : theme.text_muted
                                                    font.pixelSize: 11
                                                    font.family: "monospace"
                                                    elide: Text.ElideRight
                                                    width: parent.width - 60
                                                }
                                            }
                                            MouseArea {
                                                id: railMouse
                                                anchors.fill: parent
                                                hoverEnabled: true
                                                cursorShape: Qt.PointingHandCursor
                                                onClicked: recordingsCtl.toggleChannelVisible(modelData.name)
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }

                    // viewer
                    ColumnLayout {
                        Layout.fillWidth: true
                        Layout.fillHeight: true
                        spacing: 8

                        RowLayout {
                            Layout.fillWidth: true
                            spacing: 8
                            AppButton { text: "⏮ Start"; kind: "ghost"; onClicked: recordingsCtl.viewerReset() }
                            AppButton { text: "◀"; kind: "ghost"; onClicked: recordingsCtl.viewerPan(-1) }
                            AppButton { text: "▶"; kind: "ghost"; onClicked: recordingsCtl.viewerPan(1) }
                            AppButton { text: "−"; kind: "ghost"; onClicked: recordingsCtl.viewerZoom(0.67) }
                            AppButton { text: "+"; kind: "ghost"; onClicked: recordingsCtl.viewerZoom(1.5) }
                            Text {
                                text: recordingsCtl.viewerWindowText
                                color: theme.text_muted
                                font.pixelSize: 11
                                font.family: "monospace"
                            }
                            Item { Layout.fillWidth: true }
                            CheckBox {
                                id: normCheck
                                text: "Normalise"
                                checked: recordingsCtl.viewerNormalize
                                onToggled: recordingsCtl.setViewerNormalize(checked)
                                contentItem: Text {
                                    text: normCheck.text
                                    color: theme.text_secondary
                                    font.pixelSize: 12
                                }
                                indicator: Rectangle {
                                    width: 14; height: 14; radius: 3
                                    anchors.verticalCenter: parent.verticalCenter
                                    color: normCheck.checked ? theme.accent : "transparent"
                                    border.color: normCheck.checked ? theme.accent : theme.border
                                }
                            }
                            AppButton {
                                text: "Save window…"
                                kind: "ghost"
                                enabled: recordingsCtl.viewerHasData
                                onClicked: recordingsCtl.requestDerive()
                            }
                        }

                        Rectangle {
                            Layout.fillWidth: true
                            Layout.fillHeight: true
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
                            // helper object so paint code stays readable
                            QtObject {
                                id: pageSig
                                function paint() {
                                    var ctx = sigCanvas.getContext("2d")
                                    ctx.reset()
                                    var rows = recordingsCtl.viewerRows
                                    var cols = recordingsCtl.viewerCols
                                    var data = recordingsCtl.viewerData
                                    var names = recordingsCtl.viewerNames
                                    var hasData = recordingsCtl.viewerHasData
                                    var w = sigCanvas.width, h = sigCanvas.height
                                    if (!hasData || rows === 0 || cols === 0) {
                                        ctx.fillStyle = theme.text_muted
                                        ctx.font = "12px sans-serif"
                                        var msg = recordingsCtl.viewerLoading ? "Loading window…"
                                            : recordingsCtl.viewerError !== "" ? recordingsCtl.viewerError
                                            : recordingsCtl.detail.canSignal ? "No data in this window."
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
                                    var t0 = recordingsCtl.viewerT0
                                    var t1 = recordingsCtl.viewerT1
                                    var span = Math.max(1e-9, t1 - t0)
                                    var norm = recordingsCtl.viewerNormalize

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
                                    var evs = recordingsCtl.eventRows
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

                            // pan (drag) + zoom (wheel, debounced)
                            MouseArea {
                                anchors.fill: parent
                                acceptedButtons: Qt.LeftButton
                                property real accum: 0
                                onPressed: { accum = 0; lastX = mouse.x }
                                onPositionChanged: {
                                    if (pressed) accum += mouse.x - lastX; lastX = mouse.x
                                }
                                onReleased: {
                                    if (Math.abs(accum) > 4) {
                                        var frac = accum / Math.max(50, parent.width - 90)
                                        recordingsCtl.viewerPan(frac)
                                    }
                                }
                                property real lastX: 0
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
                                    if (Math.abs(f - 1) > 0.01) recordingsCtl.viewerZoom(f)
                                }
                            }
                        }
                    }
                }
            }

            // -- Events & annotations tab -----------------------------------------------------
            Card {
                Layout.fillWidth: true
                Layout.fillHeight: true
                visible: tabKey === "events"
                RowLayout {
                    anchors.fill: parent
                    anchors.margins: 12
                    spacing: 12

                    // list
                    Rectangle {
                        Layout.fillWidth: true
                        Layout.fillHeight: true
                        radius: 8
                        color: theme.bg
                        border.color: theme.line
                        ColumnLayout {
                            anchors.fill: parent
                            anchors.margins: 8
                            spacing: 6
                            RowLayout {
                                Layout.fillWidth: true
                                Text {
                                    text: "Timeline markers"
                                    color: theme.text_muted
                                    font.pixelSize: 11
                                    font.weight: Font.DemiBold
                                }
                                Item { Layout.fillWidth: true }
                                AppButton { text: "Export…"; kind: "ghost"; onClicked: recordingsCtl.requestExportAnnotations() }
                            }
                            ListView {
                                Layout.fillWidth: true
                                Layout.fillHeight: true
                                clip: true
                                model: recordingsCtl.eventRows
                                delegate: Rectangle {
                                    width: ListView.view.width
                                    height: evText.implicitHeight + 14
                                    radius: 6
                                    color: evMouse.containsMouse ? theme.hover : "transparent"
                                    RowLayout {
                                        anchors.fill: parent
                                        anchors.leftMargin: 8
                                        spacing: 10
                                        Badge {
                                            text: modelData.kind === "file" ? "file" : "user"
                                            kind: modelData.kind === "file" ? "neutral" : "accent"
                                        }
                                        Text {
                                            text: modelData.onset
                                            color: theme.text_muted
                                            font.pixelSize: 11
                                            font.family: "monospace"
                                            Layout.preferredWidth: 80
                                        }
                                        Text {
                                            text: modelData.duration
                                            color: theme.text_muted
                                            font.pixelSize: 11
                                            font.family: "monospace"
                                            Layout.preferredWidth: 70
                                        }
                                        Text {
                                            id: evText
                                            text: modelData.description
                                            color: theme.text_secondary
                                            font.pixelSize: 12
                                            elide: Text.ElideRight
                                            Layout.fillWidth: true
                                        }
                                        Row {
                                            visible: modelData.editable
                                            spacing: 4
                                            AppButton {
                                                text: "Edit"
                                                kind: "ghost"
                                                onClicked: {
                                                    page.annEditId = modelData.id
                                                    page.annEditing = true
                                                    annOnset.text = String(modelData.onsetS || 0)
                                                    annDur.text = modelData.duration === "—" ? "0" : modelData.duration.replace(" s", "")
                                                    annText.text = modelData.description
                                                }
                                            }
                                            AppButton {
                                                text: "Delete"
                                                kind: "ghost"
                                                onClicked: recordingsCtl.deleteAnnotation(modelData.id)
                                            }
                                        }
                                    }
                                    MouseArea {
                                        id: evMouse
                                        anchors.fill: parent
                                        hoverEnabled: true
                                    }
                                }
                            }
                        }
                    }

                    // annotation form
                    Rectangle {
                        Layout.preferredWidth: 250
                        Layout.fillHeight: true
                        radius: 8
                        color: theme.surface_alt
                        border.color: theme.line
                        ColumnLayout {
                            anchors.fill: parent
                            anchors.margins: 12
                            spacing: 10
                            Text {
                                text: page.annEditing ? "Edit annotation" : "New annotation"
                                color: theme.text
                                font.pixelSize: 13
                                font.weight: Font.DemiBold
                            }
                            Text {
                                text: "Stored in OBrian Desktop state — the source file is never modified."
                                color: theme.text_muted
                                font.pixelSize: 11
                                wrapMode: Text.WordWrap
                                Layout.fillWidth: true
                            }
                            Input {
                                id: annOnset
                                placeholderText: "Onset (s)"
                                Layout.fillWidth: true
                            }
                            Input {
                                id: annDur
                                placeholderText: "Duration (s)"
                                Layout.fillWidth: true
                            }
                            TextArea {
                                id: annText
                                placeholderText: "Description…"
                                color: theme.text
                                font.pixelSize: 12
                                wrapMode: Text.Wrap
                                selectByMouse: true
                                background: Rectangle {
                                    radius: 7
                                    color: theme.bg
                                    border.color: theme.border
                                }
                                padding: 8
                                Layout.fillWidth: true
                                Layout.preferredHeight: 56
                            }
                            RowLayout {
                                Layout.fillWidth: true
                                Item { Layout.fillWidth: true }
                                AppButton {
                                    visible: page.annEditing
                                    text: "Cancel"
                                    kind: "ghost"
                                    onClicked: { page.annEditing = false; page.annEditId = "" }
                                }
                                AppButton {
                                    text: page.annEditing ? "Update" : "Add"
                                    onClicked: {
                                        var onset = parseFloat(annOnset.text) || 0
                                        var dur = parseFloat(annDur.text) || 0
                                        var txt = annText.text
                                        if (page.annEditing) {
                                            recordingsCtl.updateAnnotation(page.annEditId, onset, dur, txt)
                                            page.annEditing = false
                                            page.annEditId = ""
                                        } else {
                                            recordingsCtl.addAnnotation(onset, dur, txt)
                                        }
                                        annOnset.text = ""
                                        annDur.text = ""
                                        annText.text = ""
                                    }
                                }
                            }
                        }
                    }
                }
            }

            // -- Spatial tab ---------------------------------------------------------------------
            Card {
                Layout.fillWidth: true
                Layout.fillHeight: true
                visible: tabKey === "spatial"
                ColumnLayout {
                    anchors.fill: parent
                    anchors.margins: 16
                    spacing: 10
                    Text {
                        Layout.fillWidth: true
                        visible: !recordingsCtl.spatialAvailable
                        text: "No spatial metadata — this recording has no channel position information, so a sensor layout cannot be shown. Positions come from the file header (e.g. MNE .fif/.vhdr electrode coils) or a .json sidecar 'channel_positions' key."
                        color: theme.text_secondary
                        font.pixelSize: 13
                        wrapMode: Text.WordWrap
                    }
                    Item {
                        Layout.fillWidth: true
                        Layout.fillHeight: true
                        visible: recordingsCtl.spatialAvailable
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
                                    var pts = recordingsCtl.spatialPoints
                                    if (!pts || pts.length === 0) {
                                        ctx.fillStyle = theme.text_muted
                                        ctx.font = "12px sans-serif"
                                        ctx.fillText("Position data present but empty after filtering.", 16, 26)
                                        return
                                    }
                                    // positions carry their channel name — labels
                                    // stay aligned even when some channels lack
                                    // real coordinates (all-zero points are dropped
                                    // by the controller).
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
                                    target: recordingsCtl
                                    function onSpatialChanged() { topoCanvas.requestPaint() }
                                }
                            }
                        }
                    }
                }
            }

            // -- Metadata tab ------------------------------------------------------------------------
            Card {
                Layout.fillWidth: true
                Layout.fillHeight: true
                visible: tabKey === "metadata"
                ColumnLayout {
                    anchors.fill: parent
                    anchors.margins: 12
                    spacing: 10
                    RowLayout {
                        Layout.fillWidth: true
                        Text {
                            text: "Structured metadata — export includes inspection details and annotations"
                            color: theme.text_muted
                            font.pixelSize: 12
                        }
                        Item { Layout.fillWidth: true }
                        AppButton { text: "Export JSON…"; kind: "ghost"; onClicked: recordingsCtl.requestExportMetadata() }
                    }
                    Flickable {
                        Layout.fillWidth: true
                        Layout.fillHeight: true
                        contentHeight: metaSectionsCol.implicitHeight
                        clip: true
                        Column {
                            id: metaSectionsCol
                            width: parent.width
                            spacing: 12
                            Repeater {
                                model: recordingsCtl.metadataSections
                                delegate: Rectangle {
                                    width: metaSectionsCol.width
                                    height: secCol.implicitHeight + 20
                                    radius: 8
                                    color: theme.surface_alt
                                    border.color: theme.line
                                    Column {
                                        id: secCol
                                        anchors.fill: parent
                                        anchors.margins: 10
                                        spacing: 6
                                        Text {
                                            text: modelData.title
                                            color: theme.text
                                            font.pixelSize: 13
                                            font.weight: Font.DemiBold
                                        }
                                        Grid {
                                            columns: 2
                                            columnSpacing: 20
                                            rowSpacing: 4
                                            Repeater {
                                                model: modelData.rows
                                                delegate: Row {
                                                    spacing: 8
                                                    Text {
                                                        text: modelData.k
                                                        color: theme.text_muted
                                                        font.pixelSize: 11
                                                        font.family: "monospace"
                                                        width: 140
                                                    }
                                                    Text {
                                                        text: modelData.v
                                                        color: theme.text_secondary
                                                        font.pixelSize: 11
                                                        font.family: "monospace"
                                                        elide: Text.ElideRight
                                                        width: Math.min(500, metaSectionsCol.width - 340)
                                                    }
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }

            // -- Compare tab ------------------------------------------------------------------------------
            Card {
                Layout.fillWidth: true
                Layout.fillHeight: true
                visible: tabKey === "compare"
                ColumnLayout {
                    anchors.fill: parent
                    anchors.margins: 16
                    spacing: 12
                    visible: !recordingsCtl.comparisonVisible
                    Text {
                        Layout.fillWidth: true
                        text: "Select another recording from the library to compare metadata side by side. Comparison shows factual differences — matching formats do not imply the recordings are scientifically comparable."
                        color: theme.text_secondary
                        font.pixelSize: 13
                        wrapMode: Text.WordWrap
                    }
                    AppButton {
                        text: "Choose recording…"
                        onClicked: recordingsCtl.startCompare()
                    }
                }
                ColumnLayout {
                    anchors.fill: parent
                    anchors.margins: 16
                    spacing: 10
                    visible: recordingsCtl.comparisonVisible
                    RowLayout {
                        Layout.fillWidth: true
                        Text {
                            text: recordingsCtl.comparisonTitle
                            color: theme.text
                            font.pixelSize: 14
                            font.weight: Font.DemiBold
                        }
                        Item { Layout.fillWidth: true }
                        AppButton { text: "Change…"; kind: "ghost"; onClicked: recordingsCtl.startCompare() }
                        AppButton { text: "Clear"; kind: "ghost"; onClicked: recordingsCtl.clearCompare() }
                    }
                    Rectangle {
                        Layout.fillWidth: true
                        Layout.fillHeight: true
                        radius: 8
                        color: theme.bg
                        border.color: theme.line
                        ListView {
                            anchors.fill: parent
                            anchors.margins: 8
                            clip: true
                            model: recordingsCtl.comparisonRows
                            delegate: Rectangle {
                                width: ListView.view.width
                                height: 30
                                radius: 5
                                color: modelData.differs ? Qt.rgba(theme.accent.r, theme.accent.g, theme.accent.b, 0.07) : "transparent"
                                RowLayout {
                                    anchors.fill: parent
                                    anchors.leftMargin: 10
                                    spacing: 14
                                    Text {
                                        text: modelData.field
                                        color: theme.text_muted
                                        font.pixelSize: 12
                                        Layout.preferredWidth: 160
                                    }
                                    Text {
                                        text: modelData.left
                                        color: theme.text
                                        font.pixelSize: 12
                                        font.family: "monospace"
                                        elide: Text.ElideRight
                                        Layout.fillWidth: true
                                    }
                                    Text {
                                        text: modelData.right
                                        color: theme.text_secondary
                                        font.pixelSize: 12
                                        font.family: "monospace"
                                        elide: Text.ElideRight
                                        Layout.fillWidth: true
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    // -- compare picker dialog -----------------------------------------------------------------
    Dialog {
        id: compareDialog
        anchors.centerIn: parent
        modal: true
        standardButtons: Dialog.NoButton
        width: 380
        height: Math.min(420, compareList.contentHeight + 90)
        background: Rectangle { radius: 10; color: theme.surface; border.color: theme.border }
        header: Text {
            text: "Compare with…"
            color: theme.text
            font.pixelSize: 15
            font.weight: Font.DemiBold
            padding: 16
        }
        contentItem: ListView {
            id: compareList
            clip: true
            model: recordingsCtl.compareCandidates
            delegate: ItemDelegate {
                width: compareList.width
                text: modelData.name
                onClicked: {
                    recordingsCtl.pickCompare(modelData.id)
                    compareDialog.close()
                }
                contentItem: Text {
                    text: parent.text
                    color: theme.text
                    font.pixelSize: 13
                    elide: Text.ElideRight
                    leftPadding: 8
                }
                background: Rectangle {
                    radius: 6
                    color: parent.highlighted ? theme.hover : "transparent"
                }
            }
        }
    }
    Connections {
        target: recordingsCtl
        function onComparePickerRequested() { compareDialog.open() }
        function onLocateRequested(path) {
            Qt.openUrlExternally("file://" + path)
        }
        function onImportBatchDone(ok, fail) {
            if (ok > 0 || fail > 0) {
                app.notify("Import",
                    "Imported " + ok + " recording(s)" + (fail > 0 ? ", " + fail + " failed" : ""))
            }
        }
    }

    // Multi-file import — probe-free batch path (same as drag & drop).
    Labs.FileDialog {
        id: multiImportDialog
        title: "Import recordings"
        fileMode: Labs.FileDialog.OpenFiles
        nameFilters: ["Neuro data (*.npy *.npz *.fif *.edf *.bdf *.vhdr *.snirf *.nir *.hdr)", "All files (*)"]
        onAccepted: recordingsCtl.importPaths(selectedFiles)
    }
}
