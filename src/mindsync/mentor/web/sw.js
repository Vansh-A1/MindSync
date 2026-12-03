// No health data, connection tickets, cached conversations or microphone access.
self.addEventListener('push',event=>{
  event.waitUntil(self.registration.showNotification('MindSync is checking in',{
    body:'An optional private check-in is available. Open MindSync to answer.',
    tag:'mindsync-check-in',data:{url:'/mentor'},requireInteraction:false
  }));
});
self.addEventListener('notificationclick',event=>{
  event.notification.close();
  event.waitUntil(clients.matchAll({type:'window',includeUncontrolled:true}).then(windows=>{
    const page=windows.find(w=>new URL(w.url).pathname==='/mentor');
    return page?page.focus():clients.openWindow('/mentor');
  }));
});
