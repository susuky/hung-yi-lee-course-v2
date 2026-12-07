
// draw circle radius r centered at (x,y)
function drawCircle(ctx, x, y, r){
  ctx.beginPath();
  ctx.arc(x, y, r, 0, Math.PI*2, true); 
  ctx.closePath();
  ctx.stroke();
  ctx.fill();
}

function drawRect(ctx, x, y, w, h, r, g, b){
	
  ctx.beginPath();
  if(typeof r !== "undefined") {
  	// set color too
  	if(typeof g !== "undefined") {
  		ctx.fillStyle = 'rgb(' + Math.floor(255.0*r) + ','+ Math.floor(255.0*g) +','+ Math.floor(255.0*b) +')';
  	} else {
  		// grayscale
  		ctx.fillStyle = 'rgb(' + Math.floor(255.0*r) + ','+ Math.floor(255.0*r) +','+ Math.floor(255.0*r) +')';
  	}
  }
  ctx.rect(x,y,w,h);
  ctx.closePath();
  ctx.fill();
  ctx.stroke();
}
