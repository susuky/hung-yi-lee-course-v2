/*
NOTE:
1. jQuery version 1.61: effect xml read in IE
2. hasVideo: set by php in index.html
3. sync webcam by fs status

TODO:
1. loading status, sync
2. no UI
*/
var fsp = {};
var toc;
var tabindex = 1;
var tmrLayout = 0;
var prevWin = {'w': 0, 'h':0};

var mp4_src = "";

var mp4_fs;
var mp4_video;

var hasVideo = true;

var initLayout = false;
function layout()
{
    tmrLayout = 0;
    
    var fsW = fsp.screen.width;
    var fsH = fsp.screen.height;
    
    var W = $(window).width();
    var H = $(window).height();
    if (W == prevWin.w && H == prevWin.h) return;
    prevWin.w = W;
    prevWin.h = H;
    
    // 1. set width & height of wrapper
    W = W - padW("wrapper");
    H = H - padH("wrapper");
    $('#wrapper').width(W);
    $('#wrapper').height(H);
    
    // 2. set height of main
    $('#main').height($('#wrapper').height() - padH("main"));
    
    // 3. set height of fs
    var h = $('#main').height() - $('#header').outerHeight(true) - padH('content') - padH('fs');
    $('#fs').height(h);
    
    if (!initLayout) {
        // 4. set width of ctrl
        var w = Math.max(fsp.photo.width, fsp.video.width);
        if (w < 200) w = 200;
        $('#ctrl').width(w + padW("photo"));
    }
    
    // 5. calc exp width of fs
    var ratio = fsW / fsH;
    var expW = cInt((h - 4) * ratio) + 4; // 4: border + padding of swf
    
    // 6. set margin of main to fit real width
    setMarginW("main", 0);
    var realW = W - padW("main") - padW("content") - padW("fs") - $("#ctrl").outerWidth(true);
    if (expW < realW) {
        var dW = realW - expW;
        setMarginW("main", dW);
    }
    
    // 7. set width of main
    $('#main').width(W - padW("main"));
    
    // 8. set width of fs
    $('#fs').width($('#main').width() - padW("fs") - $("#ctrl").outerWidth(true));
       

	var pH = Math.max(fsp.photo.height, fsp.video.height);
	$('#outline').height(h - pH - 18);
    

    //alert(mp4_fs.width);
    // 9. set media size
    //if(-1 == navigator.userAgent.indexOf("MSIE")){
    //   mp4_fs.width = $('#fs').width();
    //   mp4_fs.height = $('#fs').height();
    //}

    if(!initLayout){
       //$('#fs').html(wmv("wmv_fs", "media.wmv", 1,$('#fs').width(),$('#fs').height() )); 
       //$('#photo').html("<div id=mp4Box>" + wmv("wmv_video", "video/video_120.wmv", 0,160,120) + "</div>");

       $('#fs').html(wmv("wmv_fs", "media.wmv", 1,$('#fs').width(),$('#fs').height() )); 

   
       if (hasVideo)
          $('#photo').html("<div id=mp4Box>" + wmv("wmv_video", "video/video.wmv", 0, fsp.video.width, fsp.video.height) + "</div>");
       else
          $('#photo').html("<img id='imgPhoto' src='" + fsp.photo.src + "'>");
      

    }

    initLayout = true;
}

function onResize() {
    if (tmrLayout != 0) clearTimeout(tmrLayout);
    tmrLayout = setTimeout("layout()", 200);
}

function readyInit()
{
	if (typeof projectXML != "undefined")
	{
		loadfsp_xml(projectXML);
        init();
	}
	else
	{
		if (typeof powercam != "undefined") 
		{
			loadfsp_js();
			init();
		}
		else 
		{
			$.get("prj/project.xml", function(xml) 
			{
				loadfsp_xml(xml);
				init();
			});
		}
	}
	
    mp4_fs.stretchToFit = true;
    if (hasVideo)
       mp4_video.uiMode = "none";
}

$(document).ready(function() {
		setTimeout("readyInit()", 200);
});




function init()
{
    if (fsp.video.width==0)
        hasVideo = false;
	
    if(-1 != navigator.userAgent.indexOf("MSIE"))
    	$(window).resize(onResize);

    layout();

    $('#wrapper').css("visibility", "visible");
    
    $('#title').html(fsp.title);
    $('#author').html(fsp.author);
    $('#duration').html(fmt.getstr(cInt(fmt.getms(fsp.index.duration))));
    
    if (hasVideo) {
        box = $('#mp4Box');
        box.width(fsp.video.width);
        box.height(fsp.video.height);
        mp4_video = document["wmv_video"];
        setInterval("mp4_syncVideo()", 100);
    }
    else {
        box = $('#imgPhoto');
        box.attr('src', fsp.photo.src);
        box.width(fsp.photo.width);
        box.height(fsp.photo.height);
    }
    
    var pw = $('#photo').width() - box.outerWidth();
    addPadW("photo", pw);
    
    
    var bgs = fsp.sound;
    if (typeof(bgs.src)=="string" && bgs.src != "") {
        setBgsFile(bgs.src);
        setBgsVolume(bgs.volume);
    }
    
    toc = new CToc("outline");
    toc.addItem(fsp.index.items);
    
    // $('#fs').html(getSwf(0));
    
    mp4_fs = document["wmv_fs"];
    setInterval("mp4_syncSlide()", 300);
    toc.setFocus(1);
}

function loadfsp_js()
{
    // abstract
    var node = powercam.abstract;
    fsp.title = node.title;
    fsp.author = node.author;

    // configure
    node = powercam.configure.photo;
    var size = node.size.split("x");
    fsp.photo = {
        src: node.src,
        width: cInt(size[0]),
        height: cInt(size[1])
    }
    
    node = powercam.configure.profile.video;
    size = node.size.split("x");
    fsp.video = {
        width: cInt(size[0]),
        height: cInt(size[1])
    }
    
    node = powercam.configure.profile.screen;
    size = node.size.split("x");
    fsp.screen = {
        width: cInt(size[0]),
        height: cInt(size[1])
    }
    
    node = powercam.configure.sound;
        fsp.sound = {
        src: node.src,
        volume: node.vol
    }
    
    // index
    node = powercam.index;
    fsp.index = {
        duration: node.duration,
        type: (node.type) ? node.type : "OL"
    }
    
    var items = [];
    for (var i=0; i<node.items.length; i++) {
        var item = node.items[i];
        items[i] = {
            title: makehtml(item.title),
            pos: item.pos,
            url: item.url
        }
    }
    
    items[i] = {
        title: '',
        pos: fmt.getms(fsp.index.duration),
        url: ''
    }
    
    fsp.index.items = items;
}


function loadfsp_xml(xml)
{
    if ($.browser.msie)
    {
        var xmlDoc = new ActiveXObject("Microsoft.XMLDOM");
        xmlDoc.loadXML(xml);
        xml = xmlDoc;
    }
    
    // abstract
    $(xml).find('abstract').each(function() {
        fsp.title = $(this).find('title').text();
        fsp.author = $(this).find('author').text();
    });
    
    // configure
    $(xml).find('configure').each(function() {
        var item = $(this).find('photo');
        var size = item.attr('size').split('x');
        fsp.photo = {
            src: item.text(),
            width: cInt(size[0]),
            height: cInt(size[1])
        }
        
        fsp.sound = {
            src: $(this).find('sound'),
            volume: $(this).find('sound').attr('volume')
        }
    
        size = $(this).find('profile').find('video').find('size').text().split('x');
        fsp.video = {
            width: cInt(size[0]),
            height: cInt(size[1])
        }
                             
        size = $(this).find('screen').find('size').text().split('x');
        fsp.screen = {
            width: cInt(size[0]),
            height: cInt(size[1])
        }
        fsp.showcursor = $(this).find('showcursor').text();
    });   
          
    // index
    var idx = $(xml).find('index');
    fsp.index = {
        duration: idx.attr('duration'),
        type: idx.attr('type') ? idx.attr('type') : "OL"
    }
    
    var items = [], i = 0;
    $(xml).find('item').each(function(){
        items[i++] = {
            title: makehtml($(this).find('title').text()),
            pos: $(this).find('pos').text(),
            url: $(this).find('url').text()
        }
    });
    
    items[i++] = {
        title: '',
        pos: fmt.getms(fsp.index.duration),
        url: ''
    }
    
    fsp.index.items = items;
    return;
    elems = project_elems.selectSingleNode("sequencing");
    if (elems == null) return;
    if (elems.childNodes.length == 0) return;
    seq.id = elems.getAttributeNode("id").text;
    for (i=0; i<elems.childNodes.length; i++)
    {
        var id = elems.childNodes[i].getAttributeNode("id").text;
        var item = elems.childNodes[i].selectSingleNode("item").text.replace(/,/g, " ");
        var msg = elems.childNodes[i].selectSingleNode("msg").text;
        var must = elems.childNodes[i].selectSingleNode("item").getAttributeNode("must").text;
        seq.addSlide(id, item, msg, must);
    }
}


function cInt(val)
{
    var r = parseInt(val, 10);
    return (isNaN(r)) ? 0 : r;
}

function makehtml(str) { return $('<span>').text(str).html(); }



function CToc(container)
{
    this.container = document.getElementById(container); // $(container);
    this.videoSize = "";
    this.duration = 0;
    this.length = 0;
    this.currTopic = 1;
    this.pos = new Array();
    this.len = new Array();
    this.url = new Array();
}
CToc.prototype = {
    // addItem: function(titles, pos, url)
    addItem: function(items)
    {
        this.length = items.length;
        this.duration = items[this.length-1].pos;
        var toc0 = 0, toc1 = 0, cssName, i, j;
        for (i=1; i<this.length; i++)
        {
            this.pos[i]= items[i-1].pos;
            this.url[i] = items[i-1].url;
            this.len[i] = 0;
            if (items[i-1].pos != -1)
            {
                // for html & video
                for (j=i; ;j++) if (items[j].pos != -1) break;
                this.len[i] = items[j].pos - items[i-1].pos;
            }
            
            // title
            var title = items[i-1].title, slen = " (" + fmt.getstr(cInt(this.len[i])) + ")";
            if (title.indexOf("...") == 0)
            {
                toc1 ++;
                cssName = "toc1";
                hint = title.substr(3);
                title = (fsp.index.type=="OL") ? toc0 + "." + toc1 + " " + hint : hint;
            }
            else
            {
                toc0 ++;
                toc1 = 0;
                cssName = "toc0";
                hint = title;
                title = (fsp.index.type=="OL") ? toc0 + ". " + hint : hint;
            }
            
            if (items[i-1].pos == -1) slen = "";
            var el = document.createElement("DIV");
            el.id = "toc" + i;
            el.sn = i;
            el.ref = this;
            el.className = cssName;
            el.innerHTML = "<div style='padding:3px 0px 0px 0px'>" + title + "</div><div id=thumbnail" + i + " style='display:none'></div>";
            el.title = hint + slen;
            el.onclick = this.onClick;
            el.tabIndex = tabindex++;
            el.onkeyup = this.onClick;
            el.onmouseover = this.onOver;
            el.onmouseout = this.onOut;
            
            // document.getElementById("t_1").appendChild(el);
            this.container.appendChild(el);
        }
        this.pos[i]= this.duration;
    },
    
    onClick : function()
    {
        /*
        var keycode = window.event.keyCode;
        if (keycode != 13 && keycode != 0) return;
        */
        this.ref.currTopic = this.sn;
        mp4_play(this.sn);
        return;
    },
    
    onOver: function()
    {
        if (this.sn == this.ref.currTopic) return;
        var cssName = this.className.split(" ");
        this.className = cssName[0] + " tocOver";
    },
    
    onOut: function()
    {
        if (this.sn == this.ref.currTopic) return;
        var cssName = this.className.split(" ");
        this.className = cssName[0];
    },
    
    setFocus: function(sn)
    {
        this.currTopic = sn;
        var ctrl = this.container;
        for (var i=1; i<=ctrl.childNodes.length; i++)
        {
			var item = document.getElementById("toc" + i); // $("toc" + i);
			var cssName = item.className.split(" ");
			item.className = cssName[0];
			if (i == sn)
			{
				item.className = cssName[0] + " tocFocus";
				if ((item.offsetTop < ctrl.scrollTop) || (item.offsetTop > ctrl.scrollTop+ctrl.clientHeight-20))
				{
					ctrl.scrollTop = item.offsetTop - (ctrl.clientHeight) * 0.5 ;
				}
				ctrl.focus(); // toc.focus();
			}
        } // end of for
    },
    
    getTopic: function(pos)
    {

        var i, j;
        for(i=1; i<=this.pos.length; i++) if(pos < this.pos[i]) break;
        // for html & video
        for (j=i-1; ;j--) if (this.pos[j] != -1) break;
        return j;
    },
    
    openUrl: function(url)
    {
        if (fshtml == "")
        {
            var el = $E("iframe");
            el.id = "fshtml";
            el.frameBorder = 0;
            // el.style.visibility = "hidden";
            el.style.zIndex = 101;
            el.style.position = "absolute";
            var area = getArea(oFs);
            el.style.pixelLeft = area.left;
            el.style.pixelTop = area.top;
            el.style.pixelWidth = area.width;
            el.style.pixelHeight = area.height;
            $("body").appendChild(el);
            fshtml = $("fshtml");
        }
        fshtml.style.visibility = "visible";
        fshtml.src = url;
    },
    
    getLen:      function(n) { return cInt(this.len[n]); },
    getTopicUrl: function(n) { return this.url[n]; },
    isAutoNext:  function()  { return vcr.bAutoNext; },
    hasNext:     function()  { return (this.currTopic < toc.length) ? true : false; },
    hasPrev:     function()  { return (this.currTopic > 1) ? true : false; },
    endOfTopic:  function(pos)
    {
        // 1: end of topic; 2: end of stream, interval = 70ms
        if (pos >= this.duration - 300) return 2;
        if (pos >= this.pos[this.currTopic] + this.len[this.currTopic] - 170) return 1;
        return 0;
    }
}



// ----------------------------------------------------------------------------------
var seekPos = 0;
var PAUSE = 2, PLAY = 3, SEEK = 6, SYNC = 0, STOP = 1, Transitioning = 9;
function mp4_play(n) {
    
    seekPos = (parseInt(fsp.index.items[n-1].pos) + 100) / 1000;

    mp4_fs.controls.currentPosition = seekPos;  // mp4_fs.jsplay(n);
    if (hasVideo) mp4_video.controls.currentPosition = seekPos;  // mp4_video.jsplay(n);
    
	toc.setFocus(n);
	
	if (mp4_fs.playState != PLAY)
	{
		mp4_fs.controls.play();
	}
	
	var t1 = mp4_fs.controls.currentPosition;
	while(t1 == seekPos)
	{
		t1 = mp4_fs.controls.currentPosition;
	}
    //mp4_fs.jsGoToSlide(n);  // mp4_fs.jsplay(n);
    //if (hasVideo) mp4_video.jsGoToSlide(n);  // mp4_video.jsplay(n);
}


var currSlide = -1;
function mp4_syncSlide()
{
	if (seekPos > 0)
	{
		return;
	}
	
    var pos = mp4_fs.controls.currentPosition;
    
    try {
        var n = toc.getTopic(pos * 1000);
        if (n != currSlide) {
            toc.setFocus(n);
            currSlide = n;
        }
    } catch (e) {}
}


var nSync = 0;
var syncT = 0.5, waitT = 5;
var seekInc = 1;
//var PAUSE = 0, Stopped = 1, Paused = 2, Playing = 3, Buffering = 6;
function mp4_syncVideo() {

    try {
    	var s1 = mp4_fs.playState;
    	var s2 = mp4_video.playState;
    	var p1 = mp4_fs.controls.currentPosition;
    	var p2 = mp4_video.controls.currentPosition;
    } catch (e) { return; }

    if(s1 == Transitioning) s1 = SEEK;
    if(s2 == Transitioning) s2 = SEEK;
	
    // 1. seek & sync
    if (s1 == SEEK && s2 == PLAY) mp4_video.controls.pause();
    if (s2 == SEEK && s1 == PLAY) mp4_fs.controls.pause();
    //if (s1 == SYNC && s2 != SEEK) mp4_fs.jsSyncResume();
    

    // 2. sync webcam (play/pause)
	switch (s1) {
	    case PAUSE:
	        if (s2 == PLAY) mp4_video.controls.pause();
	        break;
			
	    case PLAY:
			if (seekPos > 0)
			{
				if (p1 < seekPos)
				{
					var tmpSeekPos = seekPos + (seekPos - p1 + seekInc);
					mp4_fs.controls.currentPosition = tmpSeekPos;

					var t1 = mp4_fs.controls.currentPosition;
					while(t1 == tmpSeekPos)
					{
						t1 = mp4_fs.controls.currentPosition;
					}
					seekInc++;
				}
				else //if (p1 > seekPos)
				{
					seekPos = 0;
					seekInc = 1;
				}
			}
			
	        if (s2 == PAUSE && p1 + syncT >= p2) 
			{
				mp4_video.controls.play();
			}
			
			if (s2 == STOP)
			{
				mp4_video.controls.play();
			}
			
	        break;
			
	    case STOP:
	        if (s2 == PLAY || s2 == PAUSE) mp4_video.controls.stop();
	        break;    
			
	    case SEEK: 
			break;
			
	    case SYNC: 
			break;
	}
	
 
	// 3. sync pos
	if (p1 + syncT < p2)
	{
	    if (s2 == SEEK) return;

		if (p1 + waitT > p2) 
		{
			mp4_video.controls.pause();
			return;
		}
		
	    mp4_video.controls.currentPosition = p1 + 3;
	}
	
	if (p1 > p2 + syncT) 
	{
	    if (s2 == SEEK) return;
		
	    mp4_video.controls.currentPosition = p1 + 3;
	}
}

function ms(t) {
    var m = cInt(t * 10) / 10;
    if (cInt(m) == m) m = m + ".0";
    return m;
}

// ----------------------------------------------------------------------------------	





function CTimeFormat() {}
CTimeFormat.prototype = {
    getms: function(timet)
    {
        var t = timet.split(":");
        if (t.length == 3)
        time1 = cInt(t[0]) * 3600000 + cInt(t[1]) * 60000 + cInt(t[2]*1000);
        else
        time1 = cInt(t[0]) * 60000 + cInt(t[1]*1000);
        return time1;
    },
    
    getstr: function(sec)
    {
        sec = sec / 1000;
        var hh = cInt(sec / 3600);
        var mm = cInt((sec - hh * 3600) / 60);
        var ss = cInt(sec % 60);
        if (mm < 10) mm = "0" + mm;
        if (ss < 10) ss = "0" + ss;
        if (hh == 0) return mm + ":" + ss;
        else return hh + ":" + mm + ":" + ss;
    },
    
    trim: function(strTime)
    {
        var t = strTime.split(":");
        return (t[0] == "0") ? t[1] + ":" + t[2] : t[0] + ":" + t[1] + ":" + t[2];
    }
}

fmt = new CTimeFormat();



function padW(id) {
    var e = $("#" + id);
    return e.outerWidth(true) - e.width();
}

function padH(id) {
    var e = $("#" + id);
    return e.outerHeight(true) - e.height();
}

function setMarginW(id, px) {
    var e = $("#" + id);
    var l = cInt(px / 2);
    var r = px - l;
    e.css("margin-left", l);
    e.css("margin-right", r);
}

function addPadW(id, px) {
    var e = $("#" + id);
    var l = cInt(e.css("padding-left"));
    var r = cInt(e.css("padding-right"));
    px = px + l + r;  // current padding
    
    l = cInt(px / 2);
    r = px - l;
    e.css("padding-left", l);
    e.css("padding-right", r);
}

function mp4(id, src, ui)
{
    uiMode = (ui == 1) ? "" : "&noui=1";
    return "\
        <object id='" + id + "' width=100% height=100% codebase='http://fpdownload.macromedia.com/pub/shockwave/cabs/flash/swflash.cab#version=10,0,12,0' classid='clsid:d27cdb6e-ae6d-11cf-96b8-444553540000'> \
            <param value='always' name='allowScriptAccess'> \
            <param value='true' name='allowFullScreen'> \
            <param value='mp4.swf?playtype=mp4" + uiMode + "&url=" + src + "&script=1' name='movie'> \
            <param value='#fff' name='bgcolor'> \
            <param value='window' name='WMode'> \
        <embed width=100% height=100% type='application/x-shockwave-flash' allowscriptaccess='always' allowfullscreen='true' src='mp4.swf?playtype=mp4" + uiMode + "&url=1/&script=1' wmode='window' menu='false' name='" + id + "'> \
        </object> \
    ";
}

function wmv(id, src, ui,width,height)
{
    
    var bShowControls = '0';
    if(ui == 1) bShowControls = '1';

	var href = window.location.href;
    href = href.substr(0,href.lastIndexOf("/")+1);
    href = decodeURI(href);

    if(-1 != navigator.userAgent.indexOf("MSIE"))
	{
    return "\
        <object id='" + id + "' width=100% height=100% classid='clsid:6BF52A52-394A-11d3-B153-00C04F79FAA6' TYPE='application/x-oleobject' VIEWASTEXT> \
            <param name='url' value='" + href + src + "'> \
            <param name='showControls' value='" + ui + "'> \
            <param name='autostart' value='1'> \
        <embed width=100% height=100% type='application/x-mplayer2' autostart='1' showControls='" + ui + "' fileName='" + src + "'></embed> \
        </object> \
    ";

	}
	else
	{

    return "\
        <object id='" + id + "' width="+width+" height="+height+" TYPE='application/x-ms-wmp'> \
            <param name='url' value='" + href + src + "'> \
            <param name='showControls' value='" + ui + "'> \
            <param name='autostart' value='1'> \
	    <param name='autoSize' value='1'> \
        </object> \
    ";

	}
       
}




/*
<embed width=100% height=100% type='application/x-mplayer2' showControls='false' wmode='transparent' autostart='true' fileName='" + src + "'></embed> \
<OBJECT id='mediaPlayer' width="250" height="250" 
      classid='CLSID:22d6f312-b0f6-11d0-94ab-0080c74c7e95' 
      codebase='http://activex.microsoft.com/activex/controls/mplayer/en/nsmp2inf.cab#Version=5,1,52,701'
      standby='Loading Microsoft Windows Media Player components...' type='application/x-oleobject'>
      <param name='fileName' value="http://alezandro.serverroom.us:8474">
      <param name='animationatStart' value='true'>
      <param name='transparentatStart' value='true'>
      <param name='autoStart' value="true">
      <param name='showControls' value="true">
      <param name='loop' value="true">
      <EMBED type='application/x-mplayer2'
        pluginspage='http://microsoft.com/windows/mediaplayer/en/download/'
        id='mediaPlayer' name='mediaPlayer' displaysize='4' autosize='-1' 
        bgcolor='darkblue' showcontrols="true" showtracker='-1' 
        showdisplay='0' showstatusbar='-1' videoborder3d='-1' width="250" height="250"
        src="http://alezandro.serverroom.us:8474" autostart="true" designtimesp='5311' loop="true">
      </EMBED>
</OBJECT>
*/