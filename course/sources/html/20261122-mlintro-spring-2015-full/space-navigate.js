$(function () {
  //手機預設選單收起
  // var isAndroid = navigator.userAgent.indexOf('Android') > -1;
  // var isApple = navigator.userAgent.indexOf('Mac OS X') > -1;

  // if (isAndroid || isApple || navigator.userAgent.indexOf('Mobile') > -1 || navigator.userAgent == null) {
  //   triggerfunction();
  // }


  $("[data-toggle='tooltip']").tooltip();


  // Popover
  $('[data-toggle=popover]').popover();

  // Tooltip
  $('body').tooltip({
    selector: '[rel=tooltip]'
  });
  // $('[rel="tooltip"]').tooltip();
  // $('.table').tooltip('toggle');

  //right-Sidebar
  // $('#detail-toggle,.detail-toggle').click(function(e) {
  //   e.preventDefault();
  //   $('#wrapper').toggleClass('toggled');
  // });

  // $(document).on('click', '#detail-toggle,.detail-toggle', function (e) {
  //   e.preventDefault();
  //   $('#wrapper').toggleClass('toggled');
  // });

  //scrollable sidebar
  $('.scrollable-sidebar').slimScroll({
    height: '100%',
    size: '0px'
  });

  //Sidebar menu dropdown
  $('aside li').hover(
    function () {
      $(this).addClass('open');
    },
    function () {
      $(this).removeClass('open');
    }
  );

  //Collapsible Sidebar Menu
  $('.size-toggle').click(function() {
    if ($('#wrapper').hasClass('sidebar-mini')) {
        $("aside").css("overflow-y", "");
        $(".collapse").removeClass("in");
        $(".collapse-arrow").addClass("collapsed");
        $("[data-toggle='collapse']").removeAttr('data-toggle');
    } else {
        $("aside").css("overflow-y", "auto");
        $(".collapse-arrow").attr('data-toggle', 'collapse');
    }
  });

  //Collapsible Sidebar 儲存與分享的子Menu
  $(".collapse-mini").click(function() {
    if ($("#wrapper").hasClass("sidebar-mini")) {
        $(this).find("ul").toggleClass("open");
        if ($(this).find("ul").hasClass('open')) {
            $(this).tooltip('disable');
        } else {
            $(this).tooltip('enable');
        }
    }
  });

  $('.openable > a').click(function () {
    if (!$('#wrapper').hasClass('sidebar-mini')) {
      if (
        $(this)
          .parent()
          .children('.submenu')
          .is(':hidden')
      ) {
        $(this)
          .parent()
          .siblings()
          .removeClass('open')
          .children('.submenu')
          .slideUp();
        $(this)
          .parent()
          .addClass('open')
          .children('.submenu')
          .slideDown();
      } else {
        $(this)
          .parent()
          .removeClass('open')
          .children('.submenu')
          .slideUp();
      }
    }

    return false;
  });

  //Toggle Menu
  $('#sidebarToggle').click(function () {
    $('#wrapper').toggleClass('sidebar-display');
    $('.main-menu')
      .find('.openable')
      .removeClass('open');
    $('.main-menu')
      .find('.submenu')
      .removeAttr('style');
  });

  $(document).on('click', '#sizetoggle', function (e) {
    $('#wrapper').off('resize');

    // triggerfunction();
  });

  /*
	if(!$('#wrapper').hasClass('sidebar-mini'))	{
		if (Modernizr.mq('(min-width: 768px)') && Modernizr.mq('(max-width: 868px)')) {
			$('#wrapper').addClass('sidebar-mini');
		}
		else if (Modernizr.mq('(min-width: 869px)'))	{
			if(!$('#wrapper').hasClass('sidebar-mini'))	{
			}
		}
	}*/

  //fixed Sidebar
  $('#fixedSidebar').click(function () {
    if ($(this).prop('checked')) {
      $('aside').addClass('fixed');
    } else {
      $('aside').removeClass('fixed');
    }
  });

  //Check all	checkboxes
  // $('.chk-item').click(function () {
  //   if ($(this).is(':checked')) {
  //     $(this)
  //       .parent()
  //       .parent()
  //       .addClass('selected');
  //   } else {
  //     $(this)
  //       .parent()
  //       .parent()
  //       .removeClass('selected');
  //   }
  // });

  // $('.chk-row').click(function () {
  //   if ($(this).is(':checked')) {
  //     $(this)
  //       .parent()
  //       .parent()
  //       .parent()
  //       .addClass('selected');
  //   } else {
  //     $(this)
  //       .parent()
  //       .parent()
  //       .parent()
  //       .removeClass('selected');
  //   }
  // });
});



// function triggerfunction() {
  // $('#wrapper').toggleClass('sidebar-mini');
  // if (!!$('#wrapper').attr('class')) {
  //   if ($('#wrapper').attr('class').indexOf('sidebar-mini') === -1) {
  //     $('#sizetoggle').attr('GTM', 'left_menu_close');
  //     $('#sizetoggle span').attr('GTM', 'left_menu_close');
  //   } else {
  //     $('#sizetoggle').attr('GTM', 'left_menu_open');
  //     $('#sizetoggle span').attr('GTM', 'left_menu_open');
  //   }
  // }

  // $('.main-menu')
  //   .find('.openable')
  //   .removeClass('open');
// }

