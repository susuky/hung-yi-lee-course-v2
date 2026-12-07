var ix = (document.body.clientWidth - 200) / 2;
var iy = (document.body.clientHeight - 20) / 2;
document.write("<OBJECT ID=fsplayer style='position:absolute; width:0px; height:0px; z-index:100' CLASSID='CLSID:884C5B76-B154-45b5-A1ED-3746D0CCA352' CODEBASE='http://download.powercam.com.tw/fsplayer7.cab#version=7,0,0,725'> <param name='AutoStart' value='-1'> <param name='Cursor' value='icons/cursor.gif'> <param name='ShowMenu' value='0'> </OBJECT>");       
document.write("<img src='icons/ctrlbar.gif' id=ctrlbar style='width:0px; height:7px; cursor:hand; position:absolute; z-index:102'>");
document.write("<span id=seektips style='position:absolute; font:10px Arial; color:red; border: 1px groove black; padding:0px 3px 0px 3px; background:white; visibility:hidden; z-index:103'></span>");
document.write("<DIV ID=msgFullscreen style='position:absolute; visibility:hidden; color:white; font-size:15px; background-color:#ffaaaa; left:0px; top:0px;'> &nbsp; Opening fullscreen window ... &nbsp; </DIV>");

var fsPrevArea = {left:0, top:0, width:0, height:0};
var oMain, oTitle, oFs, oCtrl, oPhotovcr, oPhoto, oImgPhoto, oVcr, oStatus, oTime, oProgbar, oBar, oOutline;
var oPlay, oStop, oNext, oPrev, oSound, oAuto, oCursor, oSlide, oScreen;
var fsp, fshtml, ctrlbar;

var toc;
var tmr;
var vcr;
var seq;
var indexType = "OL";
var bCursor = 1;
var tabindex = 1;

var bInit = false;


// preload image
var imgPlay = new Image;            imgPlay.src = 'icons/play.gif';
var imgPlayOver = new Image;        imgPlayOver.src = 'icons/playOver.gif';
var imgPlayDown = new Image;        imgPlayDown.src = 'icons/playDown.gif';
                                    
var imgPause = new Image;           imgPause.src = 'icons/pause.gif';
var imgPauseOver = new Image;       imgPauseOver.src = 'icons/pauseOver.gif';
var imgPauseDown = new Image;       imgPauseDown.src = 'icons/pauseDown.gif';
                                    
var imgStop = new Image;            imgStop.src = 'icons/stop.gif';
var imgStopOver = new Image;        imgStopOver.src = 'icons/stopOver.gif';
var imgStopDown = new Image;        imgStopDown.src = 'icons/stopDown.gif';
                                    
var imgNext = new Image;            imgNext.src = 'icons/next.gif';
var imgNextOver = new Image;        imgNextOver.src = 'icons/nextOver.gif';
var imgNextDown = new Image;        imgNextDown.src = 'icons/nextDown.gif';
                                    
var imgPrev = new Image;            imgPrev.src = 'icons/prev.gif';
var imgPrevOver = new Image;        imgPrevOver.src = 'icons/prevOver.gif';
var imgPrevDown = new Image;        imgPrevDown.src = 'icons/prevDown.gif';

var imgFullscreen = new Image;      imgFullscreen.src = 'icons/fullscreen.gif';
var imgFullscreenOver = new Image;  imgFullscreenOver.src = 'icons/fullscreenOver.gif';
var imgFullscreenDown = new Image;  imgFullscreenDown.src = 'icons/fullscreenDown.gif';

var imgSoundOn = new Image;         imgSoundOn.src = 'icons/soundOn.gif';
var imgSoundOff = new Image;        imgSoundOff.src = 'icons/soundOff.gif';
var imgSoundOnOver = new Image;     imgSoundOnOver.src = 'icons/soundOnOver.gif';
var imgSoundOffOver = new Image;    imgSoundOffOver.src = 'icons/soundOffOver.gif';

var imgAutoOn = new Image;          imgAutoOn.src = 'icons/autoOn.gif';
var imgAutoOff = new Image;         imgAutoOff.src = 'icons/autoOff.gif';
var imgAutoOnOver = new Image;      imgAutoOnOver.src = 'icons/autoOnOver.gif';
var imgAutoOffOver = new Image;     imgAutoOffOver.src = 'icons/autoOffOver.gif';

var imgCursorOn = new Image;         imgCursorOn.src = 'icons/cursorOn.gif';
var imgCursorOff = new Image;        imgCursorOff.src = 'icons/cursorOff.gif';
var imgCursorOnOver = new Image;     imgCursorOnOver.src = 'icons/cursorOnOver.gif';
var imgCursorOffOver = new Image;    imgCursorOffOver.src = 'icons/cursorOffOver.gif';

var imgSlideOn = new Image;         imgSlideOn.src = 'icons/slideOn.gif';
var imgSlideOff = new Image;        imgSlideOff.src = 'icons/slideOff.gif';
var imgSlideOnOver = new Image;     imgSlideOnOver.src = 'icons/slideOnOver.gif';
var imgSlideOffOver = new Image;    imgSlideOffOver.src = 'icons/slideOffOver.gif';




var fspChk = 0;
function init()
{
    tmr.clear();	
	if (navigator.appName != "Microsoft Internet Explorer")
    {
        alert("fsPlayer supports IE browser only! \nPlease convert to Flash for other browsers. \n(using Publish to/Flash format)");
        return;
    }
	
	if (navigator.platform != "Win32")
	{
		alert("fsPlayer supports 32 bit IE browser only!");
        return;
	}
    
    if (!install_fsplayer())
    {
        tmr.ctrl.start("init()", 1000);
        return;
        
        if (fspChk++ > 50)
            alert("Please install fsPlayer!");
        else
            tmr.ctrl.start("init()", 100);
        return;
    }
    fsp.attachEvent('OnCreateFinish', init1);
    
    window.setTimeout("init2()", 1000);
}
function $(id)    { return (document.getElementById(id)) ? document.getElementById(id) : document.getElementsByTagName(id)[0]; }
function $E(tag)  { return document.createElement(tag); }

function init1() { tmr.ctrl.start("init2()", 200); }
function init2()
{
    if (bInit) return;
    
    
    
    oMain     = $("main");
    oTitle    = $("title");
    
    oFs       = $("fs");
    oCtrl     = $("ctrl");
    oPhotovcr = $("photovcr");
    oPhoto    = $("photo");
    oVcr      = $("vcr");
    oStatus   = $("status");
    oTime     = $("time");
    oProgbar  = $("progbar");
    oBar      = $("bar");
    oOutline  = $("outline");
    
    oPlay   = $("btnPlay");
    oStop   = $("btnStop");
    oNext   = $("btnNext");
    oPrev   = $("btnPrev");
    oSound  = $("btnSound");
    oAuto   = $("btnAuto");
    oCursor = $("btnCursor");
    oSlide  = $("btnSlide");
    oScreen = $("btnScreen");
    
    ctrlbar   = $("ctrlbar");
    fshtml = "";
    
    fsp = $("fsplayer");
    fsp.attachEvent('OnSeekFinish', OnSetPosFinish);
    fsp.attachEvent('OnLeaveFullScreen', OnLeaveFullscreen);
    
    // disable fullscreen control
    //if (screen.width > 1600 && screen.height > 1024) oScreen.style.visibility = "hidden";
    
    load_fsp();
    
    var url = window.location.href;
    url = url.substr(0, url.lastIndexOf("/") + 1) + "media.fs";
    if (url.indexOf("file:///") >= 0) url = unescape(url.replace("file:///", ""));      // local
    if (url.indexOf("file://") >= 0) url = unescape(url.replace("file://", "\\\\"));    // net neighbor
    if (bCursor == 0) fsp.ShowCursor = 0;
    fsp.SetFile(url);
    
    // attach vcr event handler
    var vcrCtrls = ["btnPlay", "btnStop", "btnNext", "btnPrev", "btnSound", "btnAuto", "btnCursor", "btnSlide", "btnScreen", "ctrlbar"];
    attachVcrEvents(vcrCtrls);
    
    
    layout();
    resizefs();
    setVideoPos();

    oMain.style.visibility = "visible";
    fsplayer.style.visibility = "visible";
    
    
    // set play index
    var index = 1;
    try { index = getQueryVariable("slide"); } catch (e) {}
    try { var t = opener.presIndex; if (t != undefined) index = t; } catch (e) {}
    
    bInit = true;
    LoadSlide(index);
    
    window.setInterval("monitorPlayerState()", 500);
}

function load_fsp()
{
    toc = new CToc("outline");
    
    var xmlDoc = new ActiveXObject("Microsoft.XMLDOM");
    xmlDoc.async = false;
    xmlDoc.load("project.fsp");
    
	project_elems = xmlDoc.documentElement.selectSingleNode("project");
	
    elems = project_elems.selectSingleNode("abstract");
    document.title = makehtml(elems.selectSingleNode("title").text);
    var _author = makehtml(elems.selectSingleNode("author").text);
    
    elems = project_elems.selectSingleNode("configure");
    
    // photo
    oPhoto.innerHTML = "<img id=imgPhoto src='" + elems.selectSingleNode("photo").text + "'>";
    var t = elems.selectSingleNode("photo").attributes.getNamedItem("size").nodeValue.split("x");
    oImgPhoto = $("imgPhoto");
    oImgPhoto.width = cInt(t[0]), oImgPhoto.height = cInt(t[1]);

    // configure.profile.video.size
    toc.videoSize = elems.selectSingleNode("profile").selectSingleNode("video").selectSingleNode("size").text;
    var t = toc.videoSize.split("x");
    if (oImgPhoto.width < t[0]) oImgPhoto.width = t[0];
    if (oImgPhoto.height < t[1]) oImgPhoto.height = t[1];
    
    // configure.profile.screen.size
    toc.screenSize = elems.selectSingleNode("profile").selectSingleNode("screen").selectSingleNode("size").text;
    t = toc.screenSize.split("x");

    // bgsound "configure.bgSound.src / volume"
    var bgsFile = elems.selectSingleNode("sound").text;
    var bgsVolume = elems.selectSingleNode("sound").getAttributeNode("volume").text;
    if (typeof(bgsFile)=="string" && bgsFile != "")
    {
       setBgsFile(bgsFile);
       setBgsVolume(bgsVolume);
    }

    // realcursor
    vcr.bRealCursor = (elems.selectSingleNode("realcursor").text == '1')? 1 : 0;
    fsp.RealCursor = vcr.bRealCursor;
    
    // showcursor
    elems = elems.selectSingleNode("showcursor");
    if (elems != null) bCursor = cInt(elems.text);
    

    elems = project_elems.selectSingleNode("index");
    t = elems.attributes.getNamedItem("type");
    if (t != null) indexType = t.nodeValue;
    
    t = cInt(fmt.getms(elems.attributes.getNamedItem("duration").nodeValue));
    if (_author != "") _author = _author + ", ";
    oTitle.innerHTML = document.title + " <span style='font-size:10px; font-weight:normal;'>(" + _author + fmt.getstr(t) + ")</span>";

    var titles = new Array();
    var pos = new Array();
    var url = new Array();
    var i;
    for (i=0; i<elems.childNodes.length; i++)
    {
        titles[i] = makehtml(elems.childNodes[i].selectSingleNode("title").text);
        pos[i] = cInt(elems.childNodes[i].selectSingleNode("pos").text);
        url[i] = (pos[i] == -1) ? elems.childNodes[i].selectSingleNode("url").text : "";
    }
    pos[i] = fmt.getms(elems.getAttributeNode("duration").text);
    toc.addItem(titles, pos, url);
    
    
    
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

var bgVolume = [-3500,-2500,-2000,-1500,-1200,-1000,-800,-600,-400,-200,0];
function setBgsFile(file)  { document.all("bgs").src = file; }
function setBgsVolume(vol) { document.all("bgs").volume = bgVolume[vol]; }


//var bTestLayout = true;

function layout()
{
    var bodyWidth = document.body.clientWidth;
    var bodyHeight = document.body.clientHeight;

    // reset
    var pbar = cInt(oBar.width) / ctrlbar.style.pixelWidth;
    
    oBar.width = 1;
    oFs.style.pixelWidth = 10;
    oCtrl.style.pixelWidth = 10;
    oMain.style.pixelWidth = bodyWidth;
    oMain.style.pixelHeight = bodyHeight;

    var w, h;
    h = clientHeight(oMain) - oTitle.style.pixelHeight - vSpace(oFs);
    if (h > 1024) h = 1024;
    if (h > 600 && h < 740) h = 600;
    if (h > 768 && h < 860) h = 768;
    
	if (oImgPhoto.width < 180) oImgPhoto.width = 180;
	
    var mxH;
    mxH = clientWidth(oMain) - (hSpace(oMain) + cInt(oImgPhoto.width)) + 3; 
    mxH = cInt(mxH / 4 * 3);    
    if (h > mxH) h = mxH;
    if (h > 1200) h = 1200;
    
    oMain.style.pixelHeight = h + oTitle.style.pixelHeight + vSpace(oFs) + vSpace(oMain);



    w = cInt(h * 4 / 3);  
	w = w - w % 4;
    oFs.style.pixelWidth = w + hSpace(oFs);
    oFs.style.pixelHeight = h + vSpace(oFs);
    
    var minWidth = hSpace(oMain) + oFs.style.pixelWidth + hSpace(oCtrl) + hSpace(oPhoto) + cInt(oImgPhoto.width);
    if (oMain.style.pixelWidth < minWidth) oMain.style.pixelWidth = minWidth;

    var maxWidth = minWidth;
    if (cInt(oImgPhoto.width) < 240) maxWidth += 60;
    if (oMain.style.pixelWidth > maxWidth) oMain.style.pixelWidth = maxWidth;
    
    // not 4:3
	var t = toc.screenSize.split("x");
    var recRatio = cInt(t[0]) / cInt(t[1]);
	
    // alert(recRatio);
    if (recRatio > 1.34) // > 4:3
    {
        // alert(maxWidth + ", " + bodyWidth);
        if (maxWidth < bodyWidth)
        {
			rw = (oFs.style.pixelHeight - vSpace(oFs)) * recRatio;
			rw = rw - rw % 4;
            var ext = cInt((rw + hSpace(oFs)) - oFs.style.pixelWidth);
            // alert(ext);
            if (ext + maxWidth > bodyWidth - 10)
            {
                ext = bodyWidth - oMain.style.pixelWidth;
				ext = ext - ext % 4;
            }
            // alert(ext);
            
            if (ext > 0)
            {
                // alert("before: " + ext + ", " + oMain.style.pixelWidth + ", " + oFs.style.pixelWidth);
                oMain.style.pixelWidth = oMain.style.pixelWidth + ext;
                oFs.style.pixelWidth = oFs.style.pixelWidth + ext;
                // alert("after: " + oMain.style.pixelWidth + ", " + oFs.style.pixelWidth);
            }    
            
        }
    }

    oMain.style.left = (bodyWidth - oMain.style.pixelWidth) / 2;
    oMain.style.top = (bodyHeight - oMain.style.pixelHeight) / 2;

    oCtrl.style.pixelWidth = clientWidth(oMain) - oFs.style.pixelWidth;
    oTitle.style.pixelWidth = clientWidth(oMain) - oTitle.style.pixelHeight;
    
    h = vSpace(oCtrl) + vSpace(oPhotovcr) + vSpace(oPhoto) + cInt(oImgPhoto.height) + vSpace(oVcr) + oVcr.style.pixelHeight;
    oOutline.style.pixelHeight = oFs.style.pixelHeight - h;
    
    var area = getArea(oFs);
	//var areafs = getArea(oFs);
    fsp.style.pixelLeft = area.left;
    fsp.style.pixelTop = area.top;

    if (fshtml != "")
    {
        fshtml.style.pixelLeft = area.left;
        fshtml.style.pixelTop = area.top;
    }
    window.setTimeout("setVideoPos()", 400);
    
    var area = getArea(oProgbar);
    ctrlbar.style.pixelLeft = area.left;
    ctrlbar.style.pixelTop = area.top;
    ctrlbar.style.pixelWidth = area.width;
    ctrlbar.style.pixelHeight = area.height;

    oBar.width = pbar * area.width;
	
	if (oImgPhoto.width == 180) oImgPhoto.width = 160;
	
	//if (bTestLayout)
    //{
    //    oTitle.innerHTML = "imgphoto=" + oImgPhoto.width + ", ctrlbarW=" + ctrlbar.style.pixelWidth + ", fsW=" + areafs.width + ", fsH=" + areafs.height;
    //}
	
}

function setVideoPos()
{
    var area = getArea($("imgPhoto"));
    var w = 160, h = 120;
    if (toc.videoSize.indexOf("x") > 0) {
        var vsize = toc.videoSize.split("x");
        w = parseInt(vsize[0], 10), h = parseInt(vsize[1], 10);
    }
    /* 
    if (toc.videoSize == "240x180")
    {
        w = 240, h=180;
    }
    */
    
    var offsetX = area.left - fsp.style.pixelLeft;
    var offsetY = area.top - fsp.style.pixelTop;
    var t=toc.videoSize.split("x");
    fsp.SetVideoWindowOffset(offsetX, offsetY, w, h);
    /*
    if (toc.videoSize != "")
    {
        var offsetX = area.left - fsp.style.pixelLeft;
        var offsetY = area.top - fsp.style.pixelTop;
        var t=toc.videoSize.split("x");
        fsp.SetVideoWindowOffset(offsetX, offsetY, cInt(t[0]), cInt(t[1]));
    }
    */
}

window.onresize = onWinResize;
function onWinResize()
{
    if (!bInit) return;
    layout();
    tmr.resize.start("resizefs()", 300);
}
function resizefs()
{
    tmr.resize.clear();
    var area = getArea(oFs);
    if (fsPrevArea.width == area.width && fsPrevArea.height == area.height) return;
    
    fsPrevArea = area;
    fsp.style.pixelWidth = area.width;
    fsp.style.pixelHeight = area.height;


    if (fshtml != "")
    {
        fshtml.style.pixelWidth = area.width;
        fshtml.style.pixelHeight = area.height;
    }
    
    fsp.resizeTo(area.width, area.height);
    
    if (!bInit) return;
    if (!vcr.bUrl)
    {
        vcr.bLoading = true;
        fsp.SetPos(fsp.GetPos());
        setStatus(fsp.GetPos())
    }
}



// ---------------- play a presentation ---------------------
function LoadSlide(sn)
{
    if (VerifySequence(sn) == false) sn=toc.currTopic; // sn=1;
    seq.visit(sn);
    var url = toc.getTopicUrl(sn);
    if (url == "")
    {
        vcr.bUrl = false;
        vcr.status = "Playing";
        fsSetPos(toc.pos[sn]);
        return;
    }

    vcr.bUrl = true;
    vcr.stop();
    toc.setFocus(sn);
    toc.openUrl(url);
    
    oStatus.innerHTML = "Inserted Object";
    oTime.innerHTML = "";
    oBar.width = 0;
}


var gSeekPos;
var maxT=0, avgT=0, cntT=0, allT=0, t0, t1;


function fsSetPos(pos)
{
    if (vcr.bLoading) return;
    
    tmr.clear();
    try
    {
        // Set UI
        toc.setFocus(toc.getTopic(pos));
        
        vcr.bLoading = true;
        gSeekPos = pos;
        
        t0 = new Date();
        fsp.SetPos(pos);
        tmr.ctrl.start("ShowLoadingStatus()", 500);        
     }  
     catch (e) { alert("Seek Error!"); }
}

function ShowLoadingStatus()
{
    tmr.ctrl.clear();
    if (vcr.bLoading == false) return;
        
    var w = 1;
    var p1 = fsp.LoadingPercent; if (p1 > 100) p1 = 100;
    var p2 = 0;
    var t = toc.pos[toc.currTopic];   
    var d = fsp.DecodedFrameTime;  if (d < t) d = t;
    
    if (gSeekPos - t > 0)
    {
        p2 = cInt((d - t) * 100 / (gSeekPos - t));
        w = 0.7;
    }
    var p = cInt(p1 * w + p2 * (1 - w));
    if (p > 100) p = 100;
    
    vcr.status = "Loading ... " + p + "%";    
    var s = (d > gSeekPos) ? gSeekPos : d;
    
    // setStatus(s);
    oStatus.innerHTML = vcr.status;
    tmr.ctrl.start("ShowLoadingStatus()", 100);
}

function OnLeaveFullscreen()
{
    vcr.bFullscreen = false;
    vcr.status = "Playing";
    oPlay.src = imgPause.src;
    updateProgressBar();
    // fsp.PlayState: stop(0), play(1), pause(2), end(3)
}

var bTestSeek = false;
function OnSetPosFinish()
{    
    tmr.clear();
    
    
    if (fshtml != "" && fshtml.style.visibility != "hidden")
    {
        fshtml.style.visibility = "hidden";
        fshtml.src = "blank.html";
    }

    if (bTestSeek)
    {
        t1 = new Date() - t0;
        if (maxT < t1) maxT = t1;
        cntT ++;
        allT = allT + t1;
        avgT = cInt(allT / cntT);
        oTitle.innerHTML = "count = " + cntT + ", max = " + maxT + ", avg = " + avgT;
    }

    
    //if (oSound.src == imgSoundOff.src) oSound.src = imgSoundOn.src;
    
    if (vcr.bAutoPlay)
    {
        // exception: user click stop button
        vcr.status = "Playing";
        oPlay.src = imgPause.src;
        fsp.Play();
    }
    vcr.bAutoPlay = true;
    updateProgressBar();
 
    vcr.bLoading = false;


    if (bTestSeek) tmr.seek.start("testSeek()", 8000);
}
function testSeek()
{
    var dur = fsp.GetDuration();
    
    var p = cInt(Math.random() * dur);
    fsSetPos(p);
}





//-------------------------  End of play a presentation -----------------------------








function clientWidth(el)  { return el.style.pixelWidth - hSpace(el); }
function clientHeight(el) { return el.style.pixelHeight - vSpace(el); }
function vSpace(el)       { return cInt(el.style.borderTopWidth) + cInt(el.style.borderBottomWidth) + cInt(el.style.paddingTop) + cInt(el.style.paddingBottom); }
function hSpace(el)       { return cInt(el.style.borderLeftWidth) + cInt(el.style.borderRightWidth) + cInt(el.style.paddingLeft) + cInt(el.style.paddingRight); }
function cInt(value)      { return (value == "" || value == "undefined") ? 0 : parseInt(value, 10); }
function getArea(el)
{
    var area = {left:0, top:0, width:0, height:0};
    area.left = 0;
    area.top = 0;
    var pCtrl = el.offsetParent;
    while (pCtrl)
    {
        area.top += pCtrl.offsetTop + cInt(pCtrl.style.borderTopWidth);
        area.left += pCtrl.offsetLeft + cInt(pCtrl.style.borderLeftWidth);
        pCtrl = pCtrl.offsetParent;
    }  
    
    area.top += el.offsetTop;
    area.left += el.offsetLeft;
    
    area.top += cInt(el.style.borderTopWidth) + cInt(el.style.paddingTop);
    area.left += cInt(el.style.borderLeftWidth) + cInt(el.style.paddingLeft);
    area.width = el.style.pixelWidth - hSpace(el);
    area.height = el.style.pixelHeight - vSpace(el);
    return area;
}











function uiClick()
{
    if (vcr.bLoading) return;
    
    var keycode = window.event.keyCode;
    if (keycode != 13 && keycode != 0) return;
    
    var src = window.event.srcElement.id;
    if (src == "btnPrev")   vcr.prev();
    if (src == "btnNext")   vcr.next();
    if (src == "btnAuto")   vcr.auto();
    if (src == "btnSlide")  vcr.slide();
	if (src == "btnSound")  vcr.sound();

    if (vcr.bUrl) return;
    switch (src)
    {
        case "btnPlay":   vcr.play(); break;
        case "btnStop":   vcr.bAutoPlay = false; vcr.stop(); break;
        case "btnScreen": vcr.fullscreen(); break;
		case "btnCursor": vcr.realCursor(); break;
        case "ctrlbar":
            var p = Math.ceil((window.event.x - ctrlbar.style.pixelLeft) * toc.getLen(toc.currTopic) / ctrlbar.style.pixelWidth);
            fsSetPos(p + cInt(toc.pos[toc.currTopic]));
            break;
    }
}

function uiMousedown()
{
    if (vcr.bLoading == true) return;
    
    var src = window.event.srcElement.id;
    if (src == "btnPrev" && toc.currTopic > 1) oPrev.src = imgPrevDown.src;
    if (src == "btnNext" && toc.currTopic < toc.length) if (toc.currTopic < toc.length) oNext.src = imgNextDown.src;

    if (vcr.bUrl) return;
    switch (src)
    {
        case "btnPlay":   oPlay.src = (vcr.status == "Playing") ? imgPauseDown.src : imgPlayDown.src;  break;
        case "btnStop":   if (vcr.status != "Stopped") oStop.src = imgStopDown.src;  break;
        case "btnScreen": oScreen.src = imgFullscreenDown.src; break;
    }
}

var _x, _y;
function ShowTips()
{
    seektips.style.pixelLeft = _x - 6;
    seektips.style.pixelTop = _y + 25;
    
    var _pos = Math.ceil(((_x - ctrlbar.style.pixelLeft) * toc.getLen(toc.currTopic) ) / ctrlbar.style.pixelWidth);
    seektips.innerHTML = fmt.getstr(_pos);
}
function uiMousemove()
{
    if (window.event.srcElement.id == "ctrlbar") 
    {
        _x = window.event.x;
        _y = window.event.y;
        return;
    }
    
    if (tmr.seek.tid != 0)
    {
        tmr.seek.clear();
        seektips.style.visibility = "hidden";
    }
}

function uiMouseover()
{
    if (vcr.bLoading) return;
    
    var src = window.event.srcElement.id;
    if (src == "btnPrev" && toc.currTopic > 1) oPrev.src = imgPrevOver.src;
    if (src == "btnNext" && toc.currTopic < toc.length) oNext.src = imgNextOver.src;
    
    if (vcr.bUrl) return;
    switch (src)
    {
        case "btnPlay":   oPlay.src = (vcr.status == "Playing") ? imgPauseOver.src : imgPlayOver.src;  break;
        case "btnStop":   if (vcr.status != "Stopped") oStop.src = imgStopOver.src;  break;
        case "btnScreen": oScreen.src = imgFullscreenOver.src; break;
        
        case "btnSound" : oSound.src  = (vcr.bSound) ? imgSoundOnOver.src : imgSoundOffOver.src; break;
        case "btnAuto"  : oAuto.src   = (vcr.bAutoNext) ? imgAutoOnOver.src : imgAutoOffOver.src; break;
        case "btnCursor": oCursor.src = (vcr.bRealCursor) ? imgCursorOnOver.src : imgCursorOffOver.src; break;
        case "btnSlide" : oSlide.src  = (vcr.bSlide) ? imgSlideOnOver.src : imgSlideOffOver.src; break;

        case "ctrlbar":
            seektips.style.visibility = "visible";
            tmr.seek.startInterval("ShowTips()", 100);
            break;
    }
}

function uiMouseout()
{
    var src = window.event.srcElement.id;
    switch (src)
    {
        case "btnPlay":   oPlay.src = (vcr.status == "Playing") ? imgPause.src : imgPlay.src;  break;
        case "btnStop":   oStop.src = imgStop.src;  break;
        case "btnPrev":   oPrev.src = imgPrev.src;  break;
        case "btnNext":   oNext.src = imgNext.src;  break;
        case "btnScreen": oScreen.src = imgFullscreen.src;  break;
        
        case "btnSound" : oSound.src = (vcr.bSound) ? imgSoundOn.src : imgSoundOff.src; break;
        case "btnAuto"  : oAuto.src  = (vcr.bAutoNext) ? imgAutoOn.src : imgAutoOff.src; break;
        case "btnCursor": oCursor.src = (vcr.bRealCursor) ? imgCursorOn.src : imgCursorOff.src; break;
        case "btnSlide" : oSlide.src = (vcr.bSlide) ? imgSlideOn.src : imgSlideOff.src; break;
        case "ctrlbar":
            tmr.seek.clear();
            seektips.style.visibility = "hidden";
    }
}












//------------------------------------ status control ------------------------------------
var prePos = 0;
function updateStatus()
{
    var pos = fsp.GetPos(); // ms
	var deltaPos = pos - prePos;
	var playerSeek = false;
	if ( (deltaPos > 200) || (deltaPos < 0) ) playerSeek = true;

	prePos = pos;

    var topic = toc.getTopic(pos);

	var flag = toc.endOfTopic(pos);

    if (vcr.status != "Stopped")
    {
        if (flag == 2)  // end of stream??
        {
            if (vcr.bFullscreen) vcr.leaveFullscreen();
            vcr.stop();
            setStatus(toc.pos[topic] + toc.getLen(topic) - 1);
            if (toc.currTopic < toc.length)
            {
                if (VerifySequence(this.sn) == false) return false;
                LoadSlide(toc.currTopic+1);
            }
            return false;
        }

    }

	if ( (flag == 1) && !playerSeek )  // end of section??
	{
		if (!vcr.bAutoNext && !vcr.bFullscreen)
		{
			vcr.stop();
			setStatus(
				( toc.currTopic != toc.getTopic(pos) )
					? toc.pos[toc.currTopic] + toc.getLen(toc.currTopic) - 1
					: pos
				);
			return false;
		}

		if (VerifySequence(toc.currTopic+1) == false) return;
		seq.visit(toc.currTopic+1);

		var url = toc.getTopicUrl(toc.currTopic+1);
		if (url != "")
		{
			if (vcr.bFullscreen) vcr.leaveFullscreen();
			LoadSlide(toc.currTopic+1);
			return false;
		}
	}

    return setStatus(pos);
}

function setStatus(pos)
{    
    var topic = toc.getTopic(pos);
    var duration = toc.getLen(topic);
    pos = pos - toc.pos[topic]; // pos = pos - base
    
    if (pos > duration) pos = duration;
    if (duration == 0) return false;
    
    if (vcr.bFullscreen)
    {
        fsp.SetStatus(fmt.getstr(pos) + " / " + fmt.getstr(duration));
        // return true;
    }
    
    // change topic
    if (!vcr.bLoading && (topic != toc.currTopic)) toc.setFocus(topic);
    

    // set status
    oStatus.innerHTML = vcr.status;
    oTime.innerHTML = (vcr.status.indexOf("Loading") == -1) ? fmt.getstr(pos) + " / " + fmt.getstr(duration) : "";
    var w = pos / duration * oProgbar.style.pixelWidth;
    oBar.width = (w > ctrlbar.style.pixelWidth) ? ctrlbar.style.pixelWidth : cInt(w);
    return true;
}


function updateProgressBar()
{
		if (vcr.bFullscreen == true) return;
    tmr.progbar.clear();
    if(!updateStatus()) return;
    tmr.progbar.start("updateProgressBar()", 70);
}























function CToc(container)
{
    this.container = $(container);
    this.videoSize = "";
    this.screenSize = "1024x768";
    this.duration = 0;
    this.length = 0;
    this.currTopic = 1;
    this.pos = new Array();
    this.len = new Array();
    this.url = new Array();
}
CToc.prototype = {
    addItem: function(titles, pos, url)
    {
        this.length = titles.length;
        this.duration = pos[this.length];
        var toc0 = 0, toc1 = 0, cssName, i, j;
        
        for (i=1; i<=this.length; i++)
        {
            this.pos[i]= pos[i-1];
            this.url[i] = url[i-1];
            this.len[i] = 0;
            if (pos[i-1] != -1)
            {
                // for html & video
                for (j=i; ;j++) if (pos[j] != -1) break;
                this.len[i] = pos[j] - pos[i-1];
            }

            // title
            var title = titles[i-1], slen = " (" + fmt.getstr(cInt(this.len[i])) + ")";
            if (title.indexOf("...") == 0)
            {
                toc1 ++;
                cssName = "toc1";
                hint = title.substr(3);
                title = (indexType=="OL") ? toc0 + "." + toc1 + " " + hint : hint;
            }
            else
            {
                toc0 ++;
                toc1 = 0;
                cssName = "toc0";
                hint = title;
                title = (indexType=="OL") ? toc0 + ". " + hint : hint;
            }
            if (pos[i-1] == -1) slen = "";
            
            var el = document.createElement("DIV");
            el.id = "toc" + i;
            el.sn = i;
            el.ref = this;
            el.className = cssName;
            el.innerHTML = "<div style='font:12px; padding:3px 0px 0px 0px'>" + title + "</div><div id=thumbnail" + i + " style='display:none'></div>";
            el.title = hint + slen;
                  
            el.onclick = this.onClick;
            el.tabIndex = tabindex++;
            el.onkeyup = this.onClick;
            el.onmouseover = this.onOver;
            el.onmouseout = this.onOut;
           
            this.container.appendChild(el);
        }
        this.pos[i]= this.duration;
    },

    onClick : function()
    {
        var keycode = window.event.keyCode;
        if (keycode != 13 && keycode != 0) return;
        
        if (vcr.bLoading == true) return;
        
        // if (VerifySequence(this.sn) == false) return false;
        this.ref.currTopic = this.sn;
        LoadSlide(this.ref.currTopic);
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
            var toc = $("toc" + i);
            var cssName = toc.className.split(" ");
            toc.className = cssName[0];
            if (i == sn)
            {
                toc.className = cssName[0] + " tocFocus";
                if ((toc.offsetTop < ctrl.scrollTop) || (toc.offsetTop > ctrl.scrollTop+ctrl.clientHeight-20))
                {
                    ctrl.scrollTop = toc.offsetTop - (ctrl.clientHeight) * 0.5 ;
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
    getLen: function(n) { return cInt(this.len[n]); },
    getTopicUrl: function(n) { return this.url[n]; },
    isAutoNext: function() { return vcr.bAutoNext; },
    hasNext: function() { return (this.currTopic < toc.length) ? true : false; },
    hasPrev: function() { return (this.currTopic > 1) ? true : false; },
    
    endOfTopic: function(pos)
    {
        // 1: end of topic;  2: end of stream, interval = 70ms
        if (pos >= this.duration - 300) return 2;
        if (pos >= this.pos[this.currTopic] + this.len[this.currTopic] - 170) return 1;
        return 0;
    }   
}




// auxiliary
function getQueryVariable(variable) 
{
	var query = window.location.search.substring(1);
	var vars = query.split("&");
	for (var i=0;i<vars.length;i++) 
	{
		var pair = vars[i].split("=");
		if (pair[0] == variable) 
		{
	  		return pair[1];
		}
	} 
	return 1;
}


function makehtml(text)
{
    var html = text.replace(/&/,"&amp;");
    html = html.replace(/</,"&lt;");
    html = html.replace(/>/,"&gt;");
    html = html.replace(/\r\n/,"<br>");
    html = html.replace(/\n/,"<br>");
    html = html.replace(/\r/,"<br>");
    return(html);
}



// for inconsistency state between fsplayer.dll and js UI
function monitorPlayerState()
{
    switch (fsp.PlayState) {
        case 0: // stop
            break;
        case 1: // play
            if (vcr.status != "Playing") {
                vcr.status = "Playing";
                oPlay.src = imgPause.src;
                updateProgressBar();
            }
            break;
        case 2: // pause
            if (vcr.status != "Paused") {
                vcr.status = "Paused";
                oPlay.src = imgPlayOver.src;
                updateStatus();
            }
            break;
        case 3: // end
    }
	
	switch (fsp.RealCursor) {
		case 0: // pen
			vcr.bRealCursor = 0;
            oCursor.src = imgCursorOff.src;
			break;
			
		case 1: 
			vcr.bRealCursor = 1;
            oCursor.src = imgCursorOn.src;// realcursor
	}
}

function CVcr() {
    this.bFullscreen = false;
    this.bAutoPlay = true;
    this.bUrl = false;
    this.bLoading = false;
    
    this.bSound = true;
    this.bAutoNext = true;
    this.bRealCuror = false;
    this.bSlide = false;
    this.bSlideLoaded = false;
    
    this.status = "";
}
CVcr.prototype = {
    play: function()
    {
        if (this.bLoading == true) return;
        if (this.bUrl) return;
    
        if (this.status == "Playing")
        {
            fsp.Pause();
            this.status = "Paused";
            oPlay.src = imgPlayOver.src;
            updateStatus();        
            return;
        }
        
        if (this.status == "Paused")
        {
            fsp.Resume();
            this.status = "Playing";
            oPlay.src = imgPause.src;
            updateProgressBar();
            return;
        }
        
        // default, ex. play after stop
        if (VerifySequence(this.sn) == false) return false;
        LoadSlide(toc.currTopic);
        oPlay.src = imgPause.src;
    },
    stop: function()
    {
        
        if (this.status == "Stopped") 
		{	
			this.bAutoPlay = true;
			this.bLoading = false;
			return;
		}
    
        tmr.clear();
        this.bLoading = false;
    
        fsp.Stop();
        oStop.src = imgStop.src;
        oPlay.src = imgPlay.src;
    
        this.status = "Stopped";
        updateStatus();
        
        if (!this.bAutoPlay) fsSetPos(toc.pos[toc.currTopic]);
    },
    next: function()
    {
        if (this.bLoading == true) return;
        if (toc.currTopic < toc.length)
        {
            if (VerifySequence(parseInt(toc.currTopic, 10) + 1) == false) return false;
            oNext.src = imgNext.src;
            LoadSlide(parseInt(toc.currTopic, 10) + 1);
        }    
    },
    prev: function()
    {
        if (this.bLoading == true) return;
        if (toc.currTopic > 1)
        {
            if (VerifySequence(toc.currTopic - 1) == false) return false;
            oPrev.src = imgPrev.src;
            LoadSlide(toc.currTopic - 1);
        }
    },
    sound: function()
    {
        this.bSound = !this.bSound;
        oSound.src = (this.bSound) ? imgSoundOn.src : imgSoundOff.src
        fsp.Volume = (this.bSound) ? 1 : 0;
    },
    auto: function()
    {
        this.bAutoNext = !this.bAutoNext;
        oAuto.src = (this.bAutoNext) ? imgAutoOn.src : imgAutoOff.src;
    },
    realCursor: function()
    {
        if (this.bRealCursor == 1)
        {
			this.bRealCursor = 0;
            fsp.RealCursor = 0;
            oCursor.src = imgCursorOff.src;
        }
        else
        {
			this.bRealCursor = 1;
            fsp.RealCursor = 1;
            oCursor.src = imgCursorOn.src;
        }
    },
    slide: function()
    {
        this.bSlide = !this.bSlide;
        oSlide.src = (this.bSlide) ? imgSlideOn.src : imgSlideOff.src;
        
        var dstyle = (this.bSlide) ? "block" : "none";
        for (var i=1; i<=toc.length; i++)
        {
            var ctrl = $("thumbnail" + i);
            var jpg = (toc.url[i] == "") ? toc.pos[i] : toc.url[i].substr(0, toc.url[i].indexOf("/"));
            if (!this.bSlideLoaded) ctrl.innerHTML = "<img style='width:120px; border:1px solid #aaaaaa' src='thumbnails/" + jpg + ".jpg'>";
            ctrl.style.display = dstyle;
        }
        this.bSlideLoaded = true;
    },
    fullscreen: function()
    {
        if (this.bUrl) return;
        if (this.bFullscreen) return;

        var msg = $("msgFullscreen");
        msg.style.visibility = "visible";
        msg.style.left = oMain.style.pixelLeft + oMain.style.pixelWidth - 250;
        msg.style.top = oMain.style.pixelTop + 10;
        fsp.EnterFullScreen();
        msg.style.visibility = "hidden";
        this.bFullscreen = true;
    },
    leaveFullscreen: function()
    {
        if (this.bUrl) return;
        if (!this.bFullscreen) return;
        
        fsp.LeaveFullScreen();
        this.bFullscreen = false;
    }
}
vcr = new CVcr();




function CTimer() { this.tid=0; this.type=0; }
CTimer.prototype = {
    start: function(func, ms)
    {
        this.clear(); 
        this.type = 0; // timeout
        this.tid = window.setTimeout(func, ms);
    },
    startInterval: function(func, ms)
    {
        this.clear();
        this.type = 1;
        this.tid = window.setInterval(func, ms);
    },
    clear: function()
    {
        if (this.tid != 0)
        {
            try {
                if (this.type == 0) window.clearTimeout(this.tid);
                else window.clearInterval(this.tid);
            } catch (e) {}
            this.tid = 0;
        }
    }
}
function CTimerCtrl() {
    this.resize = new CTimer();
    this.progbar = new CTimer();
    this.ctrl = new CTimer();
    this.seek = new CTimer();
    this.loading = new CTimer();
}
CTimerCtrl.prototype = {
    clear: function()
    {
        this.resize.clear();
        this.progbar.clear();
        this.ctrl.clear();
        this.seek.clear();
        this.loading.clear();
    }
}
tmr = new CTimerCtrl();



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




function VerifySequence(sn)
{
    if (seq.isReady(sn)==false && vcr.bFullscreen==false)
    {
        vcr.stop();
        var sld = seq.getSlide(sn);
        if (sld.must == "true")
        {
            alert(sld.msg);
            return false;
        }
        if (confirm(sld.msg) == false) return false;
    }
    return true;
}

function CSequence()
{
    this.id = "";
    this.slide = new Array();
}
CSequence.prototype = {
    addSlide: function(id, item, msg, must)
    {
        // alert(id + ", " + item + ", " + msg + ", " + must);
        this.slide[id] = {"id": id, "item": item, "msg": msg, "must": must};
    },
    
    visit: function(id)
    {
        this.setCookie(id);
    },
    isReady: function(id)
    {
        var visited = "  " + this.getCookie() + " ";
        
        var t = this.getItem(id);
        if (t == "") return true;
        
        t = t.split(" ");
        for (var i=0; i<t.length; i++)
        {
            if (visited.indexOf(" " + t[i] + " ") == -1) return false;
        }
        return true;
    },
    
    getItem: function(id)
    {
        return (this.hasDefined(id)) ? this.slide[id].item : "";
    },
    getMessage: function(id)
    {
        return (this.hasDefined(id)) ? this.slide[id].item : "";
    },
    getMust: function(id)
    {
        return (this.hasDefined(id)) ? this.slide[id].must : "";
    },
    getSlide: function(id)
    {
        return (this.hasDefined(id)) ? this.slide[id] : "";
    },
    hasDefined: function(id)
    {
        return (typeof(this.slide[id]) == "undefined") ? false : true;
    },
    
    
    
    setCookie: function(slideID)
    {
        var visited = this.getCookie();
        if (visited.indexOf(" " + slideID + " ") > 0) return;
        
        if (visited != "") visited += " ";
        visited = visited + slideID;
        
        var today = new Date();     
        var exdate = new Date(today.getTime() + 3 * 1000 * 60 * 60 * 24);
        document.cookie = this.id + "=" + visited + ";expires=" + exdate.toGMTString() + ";";
    },
    getCookie: function()
    {
        var aCookie = document.cookie.split("; ");
        for (var i=0; i < aCookie.length; i++)
        {
            var aCrumb = aCookie[i].split("=");
            if (this.id == aCrumb[0]) 
            return "  " + unescape(aCrumb[1]) + " ";
        }
        return "";
    }
}
seq = new CSequence();


function attachVcrEvents(vcr)
{
    for(i=0; i<vcr.length; i++)
    {
        var ctrl = $(vcr[i]);
        ctrl.onmouseup = uiClick;
        ctrl.onkeyup = uiClick;
        if (vcr[i] != "ctrlbar") ctrl.tabIndex = tabindex++;
        ctrl.onmousedown = uiMousedown;
        ctrl.onmouseover = uiMouseover;
        ctrl.onmouseout = uiMouseout;
        ctrl.onmousemove = uiMousemove;
    }
}


function install_fsplayer()
{
    fsp = $("fsplayer");
    try
    {
        if (!fsp.isReady)
        {
            showInstallMessage();
            return false;
        }
        
        var _i = $("_ii");
        if (_i != null) _i.style.visibility = "hidden";
        
        return true;
    }
    catch (e)
    {
        showInstallMessage();
        return false;
    }
}

function showInstallMessage()
{
    if ($("_ii") == null)
    {
        var _i = document.createElement("div");
        var ix = (document.body.clientWidth - 340) / 2;
        var iy = (document.body.clientHeight - 20) / 2;

        _i.style.position = "absolute"; _i.style.left = ix; _i.style.top = iy; _i.id = "_ii";
        _i.style.color = "white"; _i.style.fontSize = "15px"; _i.style.backgroundColor = "red";
        _i.innerHTML = " &nbsp; please install fsPlayer to view content. &nbsp; ";
        document.getElementsByTagName("body")[0].appendChild(_i);
    }
}


var debugln = 0;
function debug(msg)
{
    debugln ++
    if ($("_debug") == null)
    {
        var _d = document.createElement("div");
        _d.style.position = "absolute"; _d.style.left = 0; _d.style.top = 0; _d.style.height="600px"; _d.style.width="200px"; _d.id = "_debug";
        _d.style.overflow = "auto"; _d.style.backgroundColor = "yellow";
        document.getElementsByTagName("body")[0].appendChild(_d);
    }
    var ddd = $("_debug");
    ddd.innerHTML = ddd.innerHTML + "<br>" + debugln + ": " + msg;
}